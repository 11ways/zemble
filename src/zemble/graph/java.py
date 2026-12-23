"""Tree-sitter based Java symbol and reference extraction for one file.

The extractor is purely local: it never looks outside the file it is given. Every
cross-file question (which type is `Foo`, which overload does this call hit) is
left to :mod:`zemble.graph.resolve`, which sees the whole workspace.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from tree_sitter import Node, Query, QueryCursor

from zemble.graph.model import ANONYMOUS_MARKER, Edge, EdgeKind, Symbol, SymbolKind, is_test_path, make_symbol_id
from zemble.languages.catalog import JAVA_BLOCK_KINDS, JAVA_COMPLEXITY
from zemble.languages.java_source import java_parser
from zemble.languages.metrics import (
    CallableMetrics,
    Called,
    FileMetrics,
    doc_comment,
    measure_callable,
    measure_file,
    own_receivers,
)

_TYPE_DECLARATIONS: dict[str, SymbolKind] = {
    "class_declaration": SymbolKind.CLASS,
    "interface_declaration": SymbolKind.INTERFACE,
    "enum_declaration": SymbolKind.ENUM,
    "record_declaration": SymbolKind.RECORD,
    "annotation_type_declaration": SymbolKind.ANNOTATION,
}

# A type's fields; an interface or annotation type spells its own as constants.
_FIELD_DECLARATIONS = frozenset({"field_declaration", "constant_declaration"})

_BODY_NODES = frozenset({"class_body", "interface_body", "enum_body", "annotation_type_body", "enum_body_declarations"})

# Nodes that name a type in a type position.
_TYPE_NAME_NODES = frozenset({"type_identifier", "scoped_type_identifier"})

# Nodes that hold a type in a binding position (for-each, catch, resource).
_TYPE_HOLDER_NODES = frozenset(
    {"type_identifier", "scoped_type_identifier", "generic_type", "array_type", "catch_type"}
)

# Primitive and pseudo types that are never workspace symbols.
_NON_TYPES = frozenset({"var", "void", "int", "long", "short", "byte", "char", "boolean", "float", "double"})

# The `_` of a pattern that binds nothing, behind its type's name and that type's arguments.
_UNNAMED = re.compile(rb"\s*(?:[<\[][^;{}]*?)?_(?![\w$])")

# Receivers a call on the enclosing instance is written on; `super.f()` inside `f` calls the parent's method.
_JAVA_SELF_NAMES = frozenset({"this"})


@dataclass
class FileImports:
    """The import declarations of a single compilation unit."""

    explicit: dict[str, str] = field(default_factory=dict)
    wildcards: list[str] = field(default_factory=list)
    static_members: dict[str, str] = field(default_factory=dict)
    static_wildcards: list[str] = field(default_factory=list)


@dataclass
class FileExtraction:
    """Everything one file contributes to the graph before resolution."""

    file_path: str
    package: str
    symbols: list[Symbol] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    imports: FileImports = field(default_factory=FileImports)
    #: Measurements of every callable symbol with a body, keyed by symbol id.
    metrics: dict[str, CallableMetrics] = field(default_factory=dict)
    #: The whole file's measurements, or None when its language is not measured.
    file_metrics: FileMetrics | None = None


def extract_java_file(source: bytes, relative_path: str) -> FileExtraction:
    """Extract symbols and unresolved references from one Java source file.

    :param source: Raw file bytes.
    :param relative_path: Path relative to the indexed root, posix style.
    :return: The file's symbols, edges and imports.
    :raises RuntimeError: If no Java grammar is available on this platform.
    """
    parser = java_parser()
    if parser is None:
        raise RuntimeError("No tree-sitter Java grammar available")
    tree = parser.parse(source)
    extractor = _JavaExtractor(source, relative_path)
    extractor.run(tree.root_node)
    extractor.result.file_metrics = measure_file(tree, source, JAVA_COMPLEXITY, frozenset(extractor.doc_rows))
    return extractor.result


#: What this extractor read past until 2026-12-23: an interface's constants, the types and names of patterns, and a
#: record pattern the grammar takes for a call.
_ONCE_READ_PAST = "[(constant_declaration) (type_pattern) (record_pattern) (switch_label (method_invocation))] @found"


def read_anew(source: bytes) -> bool:
    """Whether rows an older zemble stored for a source leave out something this extractor reads.

    That is any source the grammar rejects by itself, and one holding a construct once read past.
    """
    parser = java_parser()
    if parser is None:
        return False
    tree = parser.grammar.parse(source)
    if tree.root_node.has_error:
        return True
    return bool(QueryCursor(Query(tree.language, _ONCE_READ_PAST), match_limit=1).captures(tree.root_node))


class _Scope:
    """Declared variable types visible at a point in a method body."""

    def __init__(self, parent: _Scope | None = None) -> None:
        """Create a scope chained to an optional parent."""
        self.parent = parent
        self.names: dict[str, str] = {}

    def declare(self, name: str, type_name: str | None) -> None:
        """Record a variable's declared type, ignoring inferred (`var`) declarations."""
        if type_name and type_name not in _NON_TYPES:
            self.names[name] = type_name

    def lookup(self, name: str) -> str | None:
        """Find a variable's declared type in this scope or an enclosing one."""
        scope: _Scope | None = self
        while scope is not None:
            if name in scope.names:
                return scope.names[name]
            scope = scope.parent
        return None


class _JavaExtractor:
    """Walks one parsed Java file and records its symbols and references."""

    def __init__(self, source: bytes, relative_path: str) -> None:
        """Prepare an extractor for one file."""
        self.source = source
        self.result = FileExtraction(file_path=relative_path, package="")
        self.is_test = is_test_path(relative_path)
        self._anon_counter = 0
        # Type variables in scope (class/method type parameters), each mapped to its erasure. They name
        # no workspace symbol, so references to them are dropped rather than left permanently unresolved.
        self._type_vars: dict[str, str] = {}
        #: The rows of every doc comment attributed to a declaration, which the file pass never reads as code.
        self.doc_rows: set[int] = set()

    # ---- helpers -------------------------------------------------------

    def text(self, node: Node) -> str:
        """Return the source text of a node with newlines and runs of spaces collapsed."""
        return " ".join(self.source[node.start_byte : node.end_byte].decode("utf-8", "replace").split())

    def _add_symbol(self, symbol: Symbol) -> Symbol:
        """Append a symbol to the extraction result."""
        self.result.symbols.append(symbol)
        return symbol

    def _add_edge(self, src_id: str, dst_name: str, kind: EdgeKind, line: int, **kwargs: object) -> None:
        """Append an unresolved edge to the extraction result."""
        if not dst_name:
            return
        self.result.edges.append(Edge(src_id=src_id, dst_name=dst_name, kind=kind, line=line, **kwargs))  # type: ignore[arg-type]

    @staticmethod
    def _line(node: Node) -> int:
        """Return the 1-indexed start line of a node."""
        return node.start_point[0] + 1

    def _doc(self, node: Node) -> int:
        """Lines of the comments directly above a declaration (annotations sit inside it), remembering their rows."""
        found = doc_comment(node, JAVA_COMPLEXITY)
        self.doc_rows.update(found.rows)
        return found.lines

    def _modifiers_of(self, node: Node) -> tuple[list[str], list[str]]:
        """Return (keyword modifiers, annotation simple names) of a declaration."""
        modifiers_node = next((child for child in node.children if child.type == "modifiers"), None)
        if modifiers_node is None:
            return [], []
        keywords = [child.type for child in modifiers_node.children if not child.is_named]
        annotations = []
        for child in modifiers_node.children:
            if child.type in ("marker_annotation", "annotation"):
                name_node = child.child_by_field_name("name")
                if name_node is not None:
                    annotations.append(self.text(name_node).rsplit(".", 1)[-1])
        return keywords, annotations

    def _annotation_args_of(self, node: Node) -> dict[str, dict[str, str]]:
        """Return the string-literal arguments of every annotation on a declaration.

        Only literals are captured: `@HawkeyeCustomElement(tag = Microcopy.WRAPPER_TAG)` names
        a constant whose value one file cannot know, and recording `Microcopy.WRAPPER_TAG` as
        the tag would read as a value it never has. The single unnamed argument is keyed
        `value`, matching how Java names it.
        """
        modifiers_node = next((child for child in node.children if child.type == "modifiers"), None)
        if modifiers_node is None:
            return {}
        captured: dict[str, dict[str, str]] = {}
        for child in modifiers_node.children:
            if child.type != "annotation":
                continue
            name_node = child.child_by_field_name("name")
            arguments = child.child_by_field_name("arguments")
            if name_node is None or arguments is None:
                continue
            values: dict[str, str] = {}
            for argument in arguments.named_children:
                if argument.type == "element_value_pair":
                    key = argument.child_by_field_name("key")
                    literal = self._string_literal(argument.child_by_field_name("value"))
                    if key is not None and literal is not None:
                        values[self.text(key)] = literal
                elif (literal := self._string_literal(argument)) is not None:
                    values.setdefault("value", literal)
            if values:
                captured[self.text(name_node).rsplit(".", 1)[-1]] = values
        return captured

    def _string_literal(self, node: Node | None) -> str | None:
        """Return a string literal node's text with its quotes removed, else None."""
        if node is None or node.type != "string_literal":
            return None
        return self.text(node).strip('"')

    def _emit_annotations(self, node: Node, owner_id: str) -> None:
        """Emit ANNOTATED_WITH edges for every annotation on a declaration."""
        modifiers_node = next((child for child in node.children if child.type == "modifiers"), None)
        if modifiers_node is None:
            return
        for child in modifiers_node.children:
            if child.type in ("marker_annotation", "annotation"):
                name_node = child.child_by_field_name("name")
                if name_node is not None:
                    self._add_edge(owner_id, self.text(name_node), EdgeKind.ANNOTATED_WITH, self._line(child))

    def _erase(self, node: Node | None) -> str | None:
        """Reduce a type node to its erased name (generics dropped, arrays kept as `[]`)."""
        if node is None:
            return None
        if node.type == "generic_type":
            base = node.child_by_field_name("type") or next((c for c in node.children if c.is_named), None)
            return self._erase(base)
        if node.type == "annotated_type":
            # `@A Foo<T>`: the annotations come first, the type they annotate last.
            return self._erase(node.named_children[-1] if node.named_children else None)
        if node.type == "array_type":
            element = self._erase(node.child_by_field_name("element"))
            return f"{element}[]" if element else None
        if node.type in _TYPE_NAME_NODES:
            return self.text(node)
        if node.type in ("integral_type", "floating_point_type", "boolean_type", "void_type"):
            return self.text(node)
        return None

    def _emit_type_refs(self, node: Node | None, owner_id: str) -> None:
        """Emit REFERENCES_TYPE edges for every named type inside a type node."""
        if node is None:
            return
        if node.type in _TYPE_NAME_NODES:
            name = self.text(node)
            if name not in _NON_TYPES and name not in self._type_vars:
                self._add_edge(owner_id, name, EdgeKind.REFERENCES_TYPE, self._line(node))
            return  # do not descend: `Map.Entry` is one reference, not two
        for child in node.children:
            self._emit_type_refs(child, owner_id)

    def _parameter_type(self, node: Node | None) -> str | None:
        """Erase a parameter's type node the way javac does: a type variable becomes its bound's erasure."""
        erased = self._erase(node)
        if erased is None:
            return None
        base, _, arrays = erased.partition("[")
        return self._type_vars.get(base, base) + (f"[{arrays}" if arrays else "")

    def _param_types(self, parameters: Node | None) -> list[str]:
        """Return the erased parameter types of a formal parameter list."""
        if parameters is None:
            return []
        types: list[str] = []
        for child in parameters.named_children:
            if child.type == "formal_parameter":
                types.append(self._parameter_type(child.child_by_field_name("type")) or "?")
            elif child.type == "spread_parameter":
                element = next((c for c in child.named_children if c.type != "variable_declarator"), None)
                erased = self._parameter_type(element)
                types.append(f"{erased}[]" if erased else "?[]")
            elif child.type == "receiver_parameter":
                continue
        return types

    def _declare_parameters(self, parameters: Node | None, scope: _Scope, owner_id: str) -> None:
        """Record parameter names and types in a scope and emit their type references."""
        if parameters is None:
            return
        for child in parameters.named_children:
            if child.type not in ("formal_parameter", "spread_parameter"):
                continue
            type_node = child.child_by_field_name("type") or next(
                (c for c in child.named_children if c.type != "variable_declarator"), None
            )
            self._emit_type_refs(type_node, owner_id)
            name_node = child.child_by_field_name("name")
            if name_node is None:
                declarator = next((c for c in child.named_children if c.type == "variable_declarator"), None)
                name_node = declarator.child_by_field_name("name") if declarator is not None else None
            if name_node is not None:
                scope.declare(self.text(name_node), self._erase(type_node))

    def _push_type_vars(self, node: Node) -> dict[str, str]:
        """Bring a declaration's type parameters into scope, returning the scope to restore afterwards.

        AIDEV-NOTE: each variable maps to its erasure (first bound, Object when unbounded, a bound
        naming another variable followed to that one's erasure), because javac writes a generic
        parameter that way and compiler facts would otherwise never map to the overload.
        """
        outer = self._type_vars
        type_parameters = node.child_by_field_name("type_parameters")
        if type_parameters is None:
            return outer
        bounds: dict[str, str | None] = {}
        for child in type_parameters.named_children:
            name = next((c for c in child.named_children if c.type == "type_identifier"), None)
            if child.type != "type_parameter" or name is None:
                continue
            bound = next((c for c in child.named_children if c.type == "type_bound"), None)
            first = bound.named_children[0] if bound is not None and bound.named_children else None
            bounds[self.text(name)] = self._erase(first)

        def erasure(variable: str, seen: frozenset[str]) -> str:
            bound = bounds[variable]
            if bound is None or bound in seen:
                return "Object"
            if bound in bounds:
                return erasure(bound, seen | {variable})
            return outer.get(bound, bound)

        self._type_vars = {**outer, **{variable: erasure(variable, frozenset()) for variable in bounds}}
        return outer

    # ---- top level -----------------------------------------------------

    def run(self, root: Node) -> None:
        """Extract the whole compilation unit."""
        package_symbol = self._read_header(root)
        container_id = package_symbol.id if package_symbol is not None else None
        prefix = self.result.package
        for child in root.named_children:
            if child.type in _TYPE_DECLARATIONS:
                self._visit_type(child, container_id, prefix)
        self.result.edges = _dedupe_edges(self.result.edges)

    def _read_header(self, root: Node) -> Symbol | None:
        """Read the package declaration and imports, returning the file's package symbol."""
        package_node = next((c for c in root.named_children if c.type == "package_declaration"), None)
        package_symbol: Symbol | None = None
        if package_node is not None:
            name_node = next((c for c in package_node.named_children), None)
            self.result.package = self.text(name_node) if name_node is not None else ""
            package_symbol = self._add_symbol(
                Symbol(
                    id=make_symbol_id(self.result.file_path, self.result.package),
                    kind=SymbolKind.PACKAGE,
                    name=self.result.package.rsplit(".", 1)[-1],
                    qualified_name=self.result.package,
                    file_path=self.result.file_path,
                    start_line=self._line(package_node),
                    end_line=self._line(package_node),
                    signature=f"package {self.result.package}",
                    is_test=self.is_test,
                )
            )
        for child in root.named_children:
            if child.type == "import_declaration":
                self._read_import(child, package_symbol)
        return package_symbol

    def _read_import(self, node: Node, package_symbol: Symbol | None) -> None:
        """Record one import declaration."""
        is_static = any(child.type == "static" for child in node.children)
        is_wildcard = any(child.type == "asterisk" for child in node.children)
        name_node = next((c for c in node.named_children if c.type in ("scoped_identifier", "identifier")), None)
        if name_node is None:
            return
        qualified = self.text(name_node)
        imports = self.result.imports
        if is_static and is_wildcard:
            imports.static_wildcards.append(qualified)
        elif is_static:
            owner, _, member = qualified.rpartition(".")
            imports.static_members[member] = owner
        elif is_wildcard:
            imports.wildcards.append(qualified)
        else:
            imports.explicit[qualified.rsplit(".", 1)[-1]] = qualified
        if package_symbol is not None:
            self._add_edge(package_symbol.id, qualified, EdgeKind.IMPORTS, self._line(node))

    # ---- type declarations ---------------------------------------------

    def _visit_type(self, node: Node, container_id: str | None, prefix: str) -> Symbol:
        """Extract one type declaration and everything inside it."""
        kind = _TYPE_DECLARATIONS[node.type]
        outer_vars = self._push_type_vars(node)
        name_node = node.child_by_field_name("name")
        name = self.text(name_node) if name_node is not None else "<anonymous>"
        qualified = f"{prefix}.{name}" if prefix else name
        modifiers, annotations = self._modifiers_of(node)
        symbol = self._add_symbol(
            Symbol(
                id=make_symbol_id(self.result.file_path, qualified),
                kind=kind,
                name=name,
                qualified_name=qualified,
                file_path=self.result.file_path,
                start_line=self._line(node),
                end_line=node.end_point[0] + 1,
                container_id=container_id,
                modifiers=modifiers,
                annotations=annotations,
                annotation_args=self._annotation_args_of(node),
                signature=self._type_signature(node, kind, name),
                is_test=self.is_test,
                doc_lines=self._doc(node),
            )
        )
        self._emit_annotations(node, symbol.id)
        self._emit_supertypes(node, symbol)
        fields = self._record_components(node, symbol)
        body = node.child_by_field_name("body")
        if body is not None:
            self._visit_body(body, symbol, qualified, fields)
        self._type_vars = outer_vars
        return symbol

    def _type_signature(self, node: Node, kind: SymbolKind, name: str) -> str:
        """Build the one-line declaration signature of a type."""
        keyword = {SymbolKind.ANNOTATION: "@interface"}.get(kind, kind.value)
        parts = [f"{keyword} {name}"]
        for field_name in ("type_parameters", "parameters", "superclass", "interfaces"):
            child = node.child_by_field_name(field_name)
            if child is not None:
                parts.append(self.text(child))
        extends_interfaces = next((c for c in node.children if c.type == "extends_interfaces"), None)
        if extends_interfaces is not None:
            parts.append(self.text(extends_interfaces))
        return " ".join(parts).replace(" <", "<").replace(" (", "(")

    def _emit_supertypes(self, node: Node, symbol: Symbol) -> None:
        """Emit EXTENDS and IMPLEMENTS edges for a type declaration, naming each supertype erased.

        AIDEV-NOTE: kept as written, `Registry<Entry>` resolved to nothing, and every generic
        supertype dropped out of the hierarchy, the derived overrides and inherited-call resolution.
        """
        superclass = node.child_by_field_name("superclass")
        interfaces = node.child_by_field_name("interfaces")
        extends_interfaces = next((c for c in node.children if c.type == "extends_interfaces"), None)
        for holder, kind in (
            (superclass, EdgeKind.EXTENDS),
            (interfaces, EdgeKind.IMPLEMENTS),
            (extends_interfaces, EdgeKind.EXTENDS),
        ):
            if holder is None:
                continue
            type_list = next((c for c in holder.named_children if c.type == "type_list"), holder)
            for child in type_list.named_children:
                name = self._erase(child)
                if name:
                    self._add_edge(symbol.id, name, kind, self._line(child))

    def _record_components(self, node: Node, owner: Symbol) -> dict[str, str]:
        """Turn record components into FIELD symbols and return the type's field table."""
        fields: dict[str, str] = {}
        parameters = node.child_by_field_name("parameters")
        if node.type != "record_declaration" or parameters is None:
            return fields
        for child in parameters.named_children:
            if child.type != "formal_parameter":
                continue
            name_node = child.child_by_field_name("name")
            type_node = child.child_by_field_name("type")
            if name_node is None:
                continue
            name = self.text(name_node)
            qualified = f"{owner.qualified_name}.{name}"
            self._add_symbol(
                Symbol(
                    id=make_symbol_id(self.result.file_path, qualified),
                    kind=SymbolKind.FIELD,
                    name=name,
                    qualified_name=qualified,
                    file_path=self.result.file_path,
                    start_line=self._line(child),
                    end_line=child.end_point[0] + 1,
                    container_id=owner.id,
                    signature=f"{self.text(type_node) if type_node else '?'} {name}",
                    is_test=self.is_test,
                )
            )
            self._emit_type_refs(type_node, owner.id)
            erased = self._erase(type_node)
            owner.param_types.append(self._parameter_type(type_node) or "?")
            if erased:
                fields[name] = erased
        return fields

    def _visit_body(self, body: Node, owner: Symbol, prefix: str, fields: dict[str, str]) -> None:
        """Extract every member of a type body."""
        fields = dict(fields)
        members = list(self._body_members(body))
        for member in members:
            if member.type in _FIELD_DECLARATIONS:
                fields.update(self._visit_field(member, owner))
        for member in members:
            self._visit_member(member, owner, prefix, fields)

    def _body_members(self, body: Node) -> list[Node]:
        """Flatten a type body, folding an enum's `enum_body_declarations` into the member list."""
        members: list[Node] = []
        for child in body.named_children:
            if child.type == "enum_body_declarations":
                members.extend(child.named_children)
            else:
                members.append(child)
        return members

    def _visit_member(self, node: Node, owner: Symbol, prefix: str, fields: dict[str, str]) -> None:
        """Dispatch one member of a type body."""
        if node.type in _TYPE_DECLARATIONS:
            self._visit_type(node, owner.id, prefix)
        elif node.type in ("method_declaration", "annotation_type_element_declaration"):
            self._visit_callable(node, owner, SymbolKind.METHOD, fields)
        elif node.type in ("constructor_declaration", "compact_constructor_declaration"):
            self._visit_callable(node, owner, SymbolKind.CONSTRUCTOR, fields)
        elif node.type == "enum_constant":
            self._visit_enum_constant(node, owner, prefix, fields)
        elif node.type in ("static_initializer", "block"):
            self._walk_statements(node, owner, _scope_with(fields), prefix)

    def _visit_field(self, node: Node, owner: Symbol) -> dict[str, str]:
        """Turn one field declaration into FIELD symbols, returning name -> erased type."""
        type_node = node.child_by_field_name("type")
        self._emit_type_refs(type_node, owner.id)
        erased = self._erase(type_node)
        modifiers, annotations = self._modifiers_of(node)
        doc_lines = self._doc(node)
        declared: dict[str, str] = {}
        for declarator in node.named_children:
            if declarator.type != "variable_declarator":
                continue
            name_node = declarator.child_by_field_name("name")
            if name_node is None:
                continue
            name = self.text(name_node)
            qualified = f"{owner.qualified_name}.{name}"
            symbol = self._add_symbol(
                Symbol(
                    id=make_symbol_id(self.result.file_path, qualified),
                    kind=SymbolKind.FIELD,
                    name=name,
                    qualified_name=qualified,
                    file_path=self.result.file_path,
                    start_line=self._line(node),
                    end_line=node.end_point[0] + 1,
                    container_id=owner.id,
                    modifiers=modifiers,
                    annotations=annotations,
                    annotation_args=self._annotation_args_of(node),
                    signature=f"{self.text(type_node) if type_node else '?'} {name}",
                    is_test=self.is_test,
                    doc_lines=doc_lines,
                )
            )
            self._emit_annotations(node, symbol.id)
            if erased:
                declared[name] = erased
            value = declarator.child_by_field_name("value")
            if value is not None:
                self._walk_statements(value, symbol, _scope_with({}), owner.qualified_name)
        return declared

    def _visit_enum_constant(self, node: Node, owner: Symbol, prefix: str, fields: dict[str, str]) -> None:
        """Extract an enum constant and, when present, its constant class body."""
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        name = self.text(name_node)
        qualified = f"{owner.qualified_name}.{name}"
        symbol = self._add_symbol(
            Symbol(
                id=make_symbol_id(self.result.file_path, qualified),
                kind=SymbolKind.ENUM_CONSTANT,
                name=name,
                qualified_name=qualified,
                file_path=self.result.file_path,
                start_line=self._line(node),
                end_line=node.end_point[0] + 1,
                container_id=owner.id,
                signature=self.text(node).split("{")[0].strip(),
                is_test=self.is_test,
            )
        )
        self._emit_annotations(node, symbol.id)
        arguments = node.child_by_field_name("arguments")
        if arguments is not None:
            self._add_edge(
                symbol.id,
                owner.name,
                EdgeKind.CALLS,
                self._line(node),
                arity=len(arguments.named_children),
                is_new=True,
            )
            self._walk_statements(arguments, symbol, _scope_with(fields), prefix)
        body = next((c for c in node.named_children if c.type == "class_body"), None)
        if body is not None:
            self._visit_body(body, symbol, qualified, fields)

    def _visit_callable(self, node: Node, owner: Symbol, kind: SymbolKind, fields: dict[str, str]) -> None:
        """Extract a method, constructor or annotation element and walk its body."""
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        outer_vars = self._push_type_vars(node)
        name = self.text(name_node)
        parameters = node.child_by_field_name("parameters")
        param_types = (
            list(owner.param_types) if node.type == "compact_constructor_declaration" else self._param_types(parameters)
        )
        modifiers, annotations = self._modifiers_of(node)
        return_node = node.child_by_field_name("type")
        qualified = f"{owner.qualified_name}.{name}"
        symbol = self._add_symbol(
            Symbol(
                id=make_symbol_id(self.result.file_path, qualified, ",".join(param_types)),
                kind=kind,
                name=name,
                qualified_name=qualified,
                file_path=self.result.file_path,
                start_line=self._line(node),
                end_line=node.end_point[0] + 1,
                container_id=owner.id,
                modifiers=modifiers,
                annotations=annotations,
                annotation_args=self._annotation_args_of(node),
                signature=self._callable_signature(node, name, parameters, return_node),
                is_test=self.is_test,
                doc_lines=self._doc(node),
                param_types=param_types,
            )
        )
        self._emit_annotations(node, symbol.id)
        self._emit_type_refs(return_node, symbol.id)
        throws = next((c for c in node.children if c.type == "throws"), None)
        self._emit_type_refs(throws, symbol.id)
        scope = _scope_with(fields)
        body_scope = _Scope(scope)
        self._declare_parameters(parameters, body_scope, symbol.id)
        body = node.child_by_field_name("body")
        if body is not None:
            self.result.metrics[symbol.id] = measure_callable(
                body,
                JAVA_COMPLEXITY,
                name,
                self.source,
                block_kinds=JAVA_BLOCK_KINDS,
                calls=self._calls,
                receivers=own_receivers(_JAVA_SELF_NAMES, owner.name),
            )
            self._walk_statements(body, symbol, body_scope, owner.qualified_name)
        self._type_vars = outer_vars

    def _callable_signature(self, node: Node, name: str, parameters: Node | None, return_node: Node | None) -> str:
        """Build the one-line signature of a callable, keeping declared generics."""
        type_parameters = node.child_by_field_name("type_parameters")
        parts: list[str] = []
        if type_parameters is not None:
            parts.append(self.text(type_parameters))
        if return_node is not None:
            parts.append(self.text(return_node))
        params = self.text(parameters) if parameters is not None else "()"
        parts.append(f"{name}{params}")
        return " ".join(parts)

    # ---- statements and expressions -------------------------------------

    def _called(self, node: Node) -> Called | None:
        """The call a node's CALLS edge is written for, receiver as written, or None when the node is no call."""
        kind = node.type
        if kind == "method_invocation":
            name = node.child_by_field_name("name")
            if name is None:
                return None
            receiver = node.child_by_field_name("object")
            return Called(self.text(name), self.text(receiver) if receiver is not None else None)
        if kind == "object_creation_expression":
            erased = self._erase(node.child_by_field_name("type"))
            return Called(erased, None) if erased else None
        if kind == "explicit_constructor_invocation":
            constructor = node.child_by_field_name("constructor")
            return Called(constructor.type, constructor.type) if constructor is not None else None
        return None

    def _calls(self, node: Node, source: bytes) -> list[Called]:
        """The calls one node makes, as the measurements read recursion; the source is the extractor's own."""
        called = self._called(node)
        return [called] if called is not None else []

    def _walk_statements(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> None:
        """Walk a body, attributing every reference to the owning symbol."""
        handler = _STATEMENT_HANDLERS.get(node.type)
        if handler is not None and handler(self, node, owner, scope, prefix):
            return
        for child in node.named_children:
            self._walk_statements(child, owner, scope, prefix)

    def _on_block(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Open a nested scope for a block."""
        inner = _Scope(scope)
        for child in node.named_children:
            self._walk_statements(child, owner, inner, prefix)
        return True

    def _on_local_variable(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Record local variable types and walk their initialisers."""
        type_node = node.child_by_field_name("type")
        self._emit_type_refs(type_node, owner.id)
        erased = self._erase(type_node)
        for declarator in node.named_children:
            if declarator.type != "variable_declarator":
                continue
            name_node = declarator.child_by_field_name("name")
            if name_node is not None:
                scope.declare(self.text(name_node), erased)
            value = declarator.child_by_field_name("value")
            if value is not None:
                self._walk_statements(value, owner, scope, prefix)
        return True

    def _on_typed_binding(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Handle for-each / resource / catch / instanceof pattern bindings."""
        type_node = node.child_by_field_name("type") or next(
            (c for c in node.named_children if c.type in _TYPE_HOLDER_NODES), None
        )
        self._emit_type_refs(type_node, owner.id)
        name_node = node.child_by_field_name("name")
        if name_node is not None:
            scope.declare(self.text(name_node), self._erase(type_node))
        for child in node.named_children:
            if child is not type_node and child is not name_node:
                self._walk_statements(child, owner, scope, prefix)
        return True

    def _on_instanceof(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Record an instanceof pattern binding and its type reference."""
        named = node.named_children
        for child in named:
            if child.type in _TYPE_NAME_NODES or child.type in ("generic_type", "array_type"):
                self._emit_type_refs(child, owner.id)
                erased = self._erase(child)
                binding = named[named.index(child) + 1] if named.index(child) + 1 < len(named) else None
                if binding is not None and binding.type == "identifier":
                    scope.declare(self.text(binding), erased)
            elif child.type != "identifier":
                self._walk_statements(child, owner, scope, prefix)
        return True

    def _on_pattern_binding(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Record what `case Circle circle` or a record pattern's `Point center` binds, and its type reference."""
        named = node.named_children
        if len(named) < 2:
            return False
        self._emit_type_refs(named[0], owner.id)
        scope.declare(self.text(named[-1]), self._erase(named[0]))
        return True

    def _on_record_pattern(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Record the reference to the record a pattern takes apart, which the grammar spells as a plain name."""
        name = node.named_children[0]
        if name.type == "identifier":
            self._add_edge(owner.id, self.text(name), EdgeKind.REFERENCES_TYPE, self._line(name))
        return False

    def _on_switch_label(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Record the types of `case Circle _, Square _`, which the parser reads as names (`java_source`)."""
        for child in node.named_children:
            if child.type in ("identifier", "field_access") and _UNNAMED.match(self.source, child.end_byte):
                self._add_edge(owner.id, self.text(child), EdgeKind.REFERENCES_TYPE, self._line(child))
            else:
                self._walk_statements(child, owner, scope, prefix)
        return True

    def _on_type_position(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Emit type references for a cast or a bare type node and walk the value."""
        type_node = node.child_by_field_name("type")
        self._emit_type_refs(type_node, owner.id)
        value = node.child_by_field_name("value")
        if value is not None:
            self._walk_statements(value, owner, scope, prefix)
        return True

    def _on_method_invocation(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Emit a CALLS edge for a method invocation and walk its receiver and arguments."""
        name_node = node.child_by_field_name("name")
        arguments = node.child_by_field_name("arguments")
        object_node = node.child_by_field_name("object")
        receiver, receiver_type = self._receiver_of(object_node, scope)
        if receiver is not None and receiver == receiver_type:
            # `Foo.bar()`: the receiver text is a type name, which is a type reference.
            self._add_edge(owner.id, receiver_type, EdgeKind.REFERENCES_TYPE, self._line(node))
        called = self._called(node)
        if name_node is not None and called is not None:
            self._add_edge(
                owner.id,
                called.name,
                EdgeKind.CALLS,
                self._line(name_node),
                arity=len(arguments.named_children) if arguments is not None else -1,
                receiver=receiver,
                receiver_type=receiver_type,
            )
        if object_node is not None:
            self._walk_statements(object_node, owner, scope, prefix)
        if arguments is not None:
            self._walk_statements(arguments, owner, scope, prefix)
        return True

    def _receiver_of(self, object_node: Node | None, scope: _Scope) -> tuple[str | None, str | None]:
        """Determine a call receiver's written text and, when known locally, its declared type."""
        if object_node is None:
            return None, None
        if object_node.type in ("this", "super"):
            return object_node.type, None
        text = self.text(object_node)
        if object_node.type == "identifier":
            declared = scope.lookup(text)
            if declared is not None:
                return text, declared
            return text, text if text[:1].isupper() else None
        if object_node.type == "object_creation_expression":
            return text, self._erase(object_node.child_by_field_name("type"))
        if object_node.type == "field_access":
            field_node = object_node.child_by_field_name("field")
            owner_node = object_node.child_by_field_name("object")
            if field_node is not None and owner_node is not None and owner_node.type == "this":
                declared = scope.lookup(self.text(field_node))
                return text, declared
            return text, text if text.rsplit(".", 1)[-1][:1].isupper() else None
        if object_node.type == "parenthesized_expression":
            inner = next((c for c in object_node.named_children), None)
            return self._receiver_of(inner, scope)
        if object_node.type == "cast_expression":
            return text, self._erase(object_node.child_by_field_name("type"))
        return text, None

    def _on_object_creation(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Emit a constructor CALLS edge and, for anonymous classes, a type symbol."""
        type_node = node.child_by_field_name("type")
        self._emit_type_refs(type_node, owner.id)
        arguments = node.child_by_field_name("arguments")
        called = self._called(node)
        erased = called.name if called is not None else None
        if erased:
            self._add_edge(
                owner.id,
                erased,
                EdgeKind.CALLS,
                self._line(node),
                arity=len(arguments.named_children) if arguments is not None else -1,
                is_new=True,
            )
        if arguments is not None:
            self._walk_statements(arguments, owner, scope, prefix)
        body = next((c for c in node.named_children if c.type == "class_body"), None)
        if body is not None:
            self._visit_anonymous(body, node, owner, prefix, erased, scope)
        return True

    def _visit_anonymous(
        self, body: Node, node: Node, owner: Symbol, prefix: str, supertype: str | None, scope: _Scope
    ) -> None:
        """Create the symbol for an anonymous class and extract its members."""
        self._anon_counter += 1
        line = self._line(node)
        name = f"{ANONYMOUS_MARKER}{line}"
        qualified = f"{prefix}${'anon'}@{line}"
        symbol = self._add_symbol(
            Symbol(
                id=make_symbol_id(self.result.file_path, qualified, str(self._anon_counter)),
                kind=SymbolKind.CLASS,
                name=name,
                qualified_name=qualified,
                file_path=self.result.file_path,
                start_line=line,
                end_line=node.end_point[0] + 1,
                container_id=owner.id,
                signature=f"new {supertype or '?'}() {{...}}",
                is_test=self.is_test,
            )
        )
        if supertype:
            # Emitted as EXTENDS; resolution rewrites it to IMPLEMENTS when the target is an interface.
            self._add_edge(symbol.id, supertype, EdgeKind.EXTENDS, line)
        self._visit_body(body, symbol, qualified, dict(scope.names))

    def _on_local_type(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Extract a class declared inside a method body."""
        self._visit_type(node, owner.id, owner.qualified_name)
        return True

    def _on_method_reference(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Emit a CALLS edge with unknown arity for a `Receiver::member` reference."""
        named = node.named_children
        if len(named) < 2:
            return True
        target, member = named[0], named[-1]
        receiver, receiver_type = self._receiver_of(target, scope)
        if member.type == "identifier":
            self._add_edge(
                owner.id,
                self.text(member),
                EdgeKind.CALLS,
                self._line(node),
                arity=-1,
                receiver=receiver,
                receiver_type=receiver_type,
            )
        elif target.type in _TYPE_NAME_NODES:
            self._emit_type_refs(target, owner.id)
        if target.type == "identifier" and self.text(target)[:1].isupper():
            self._add_edge(owner.id, self.text(target), EdgeKind.REFERENCES_TYPE, self._line(node))
        return True

    def _on_field_access(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Record a static field access on a type name as a type reference."""
        object_node = node.child_by_field_name("object")
        if object_node is not None and object_node.type == "identifier":
            text = self.text(object_node)
            if text[:1].isupper() and scope.lookup(text) is None:
                self._add_edge(owner.id, text, EdgeKind.REFERENCES_TYPE, self._line(node))
                return True
        if object_node is not None:
            self._walk_statements(object_node, owner, scope, prefix)
        return True

    def _on_explicit_constructor_invocation(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Emit a CALLS edge for a `this(...)` or `super(...)` chained constructor call."""
        called = self._called(node)
        constructor = called.name if called is not None else None
        arguments = node.child_by_field_name("arguments")
        if constructor is not None:
            self._add_edge(
                owner.id,
                constructor,
                EdgeKind.CALLS,
                self._line(node),
                arity=len(arguments.named_children) if arguments is not None else -1,
                receiver=constructor,
                is_new=True,
            )
        if arguments is not None:
            self._walk_statements(arguments, owner, scope, prefix)
        return True

    def _on_bare_type(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Emit references for a type node reached directly (throws lists, type arguments)."""
        self._emit_type_refs(node, owner.id)
        return True

    def _on_skip(self, node: Node, owner: Symbol, scope: _Scope, prefix: str) -> bool:
        """Ignore a node and everything under it (comments, literals)."""
        return True


def _dedupe_edges(edges: list[Edge]) -> list[Edge]:
    """Drop edges that repeat the same relationship on the same line.

    A single declaration mentions the same type more than once (a local variable's
    declared type and the `new` on its right hand side), which is one reference.
    """
    seen: set[tuple[str, str, str, int, int, bool]] = set()
    kept: list[Edge] = []
    for edge in edges:
        key = (edge.src_id, edge.dst_name, edge.kind.value, edge.line, edge.arity, edge.is_new)
        if key in seen:
            continue
        seen.add(key)
        kept.append(edge)
    return kept


def _scope_with(names: dict[str, str]) -> _Scope:
    """Build a root scope pre-populated with a type's field table."""
    scope = _Scope()
    scope.names.update(names)
    return scope


_STATEMENT_HANDLERS = {
    "block": _JavaExtractor._on_block,
    "local_variable_declaration": _JavaExtractor._on_local_variable,
    "enhanced_for_statement": _JavaExtractor._on_typed_binding,
    "resource": _JavaExtractor._on_typed_binding,
    "catch_formal_parameter": _JavaExtractor._on_typed_binding,
    "instanceof_expression": _JavaExtractor._on_instanceof,
    "type_pattern": _JavaExtractor._on_pattern_binding,
    "record_pattern_component": _JavaExtractor._on_pattern_binding,
    "record_pattern": _JavaExtractor._on_record_pattern,
    "switch_label": _JavaExtractor._on_switch_label,
    "cast_expression": _JavaExtractor._on_type_position,
    "method_invocation": _JavaExtractor._on_method_invocation,
    "object_creation_expression": _JavaExtractor._on_object_creation,
    "explicit_constructor_invocation": _JavaExtractor._on_explicit_constructor_invocation,
    "method_reference": _JavaExtractor._on_method_reference,
    "field_access": _JavaExtractor._on_field_access,
    "class_declaration": _JavaExtractor._on_local_type,
    "interface_declaration": _JavaExtractor._on_local_type,
    "enum_declaration": _JavaExtractor._on_local_type,
    "record_declaration": _JavaExtractor._on_local_type,
    "type_identifier": _JavaExtractor._on_bare_type,
    "scoped_type_identifier": _JavaExtractor._on_bare_type,
    "generic_type": _JavaExtractor._on_bare_type,
    "line_comment": _JavaExtractor._on_skip,
    "block_comment": _JavaExtractor._on_skip,
    "string_literal": _JavaExtractor._on_skip,
}

__all__ = ["FileExtraction", "FileImports", "extract_java_file", "read_anew"]
