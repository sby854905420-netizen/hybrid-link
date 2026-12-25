"""Two views of one public catalog: structural candidates and model-visible evidence."""
from hybridlink.relationships import family, infer, tokens
from hybridlink.table_selection.layout import identifier
from hybridlink.table_selection.prompt_v3 import SchemaPrompt
from hybridlink.samples import project


class CatalogViews:
    @staticmethod
    def needs_inference(databases):
        return not any(d.get('primary_keys') or d.get('foreign_keys') for d in databases)

    def __init__(self, databases, tokenizer):
        # Decide once per dataset. Sparse declarations in an individual DB never trigger inference.
        self.inferred = self.needs_inference(databases)
        self.search = []
        self.layouts = {}
        self.filtered = {}
        self.relations = {}
        for db in databases:
            name = db['db_id']
            if tokenizer is None:
                display = db
            else:
                display, self.filtered[name] = project(
                    db, lambda v: tokenizer.encode(v, add_special_tokens=False))
            self.layouts[name] = SchemaPrompt(display)
            if self.inferred:
                guessed = infer(db)
                self.search.append(dict(db, primary_keys=guessed['primary'], foreign_keys=guessed['foreign']))
                self.relations[name] = relation_evidence(db, guessed)
            else:
                self.search.append(db)
                self.relations[name] = []

    def prepare(self, db, level, question, tables, *, hint='', knowledge=(), columns=None):
        layout = self.layouts[db]
        names, messages = layout.prepare(level, question, tables, hint=hint, knowledge=knowledge, columns=columns)
        if not self.relations[db]:
            return names, messages
        visible = set(map(tuple, columns)) if columns is not None else {
            col for t in tables for col in layout.tables[t]}
        lines = [line for a,b,line in self.relations[db] if a in visible and b in visible]
        if lines:
            messages[0]['content'] += (
                '\nPotential joins are inferred hypotheses. Check both endpoints against the question '
                'and schema. Ignore unsupported or irrelevant relationships.')
            body, sep, instructions = messages[-1]['content'].rpartition('\n\n## Output')
            if not sep:
                raise ValueError('Unknown HybridLink prompt layout')
            messages[-1]['content'] = (body + '\n\n## Potential Join Relationships\n'
                                       + '\n'.join(lines) + sep + instructions)
        return names, messages


def relation_evidence(db, guessed):
    def key(i):
        t, c = db['column_names'][i]
        return db['table_names'][t], c

    def render(pair):
        return '.'.join(map(identifier, pair))

    types = db.get('column_types') or [''] * len(db['column_names'])
    result = []
    for i,j in guessed['foreign']:
        a,b = key(i),key(j)
        reason = ('matching normalized field names' if tokens(a[1]) == tokens(b[1])
                  else 'field and target entity name similarity')
        if types[i] and types[j] and family(types[i]) == family(types[j]):
            reason += ', compatible types'
        result.append((a,b,f'{render(a)} <-> {render(b)} (inferred from {reason})'))
    return result
