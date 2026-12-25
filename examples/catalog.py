"""Create an unlabeled five-database example using only the Python standard library."""
import json
from pathlib import Path
import sqlite3


def main():
    root = Path(__file__).resolve().parents[1] / 'run' / 'example'
    sql = root / 'databases'
    sql.mkdir(parents=True, exist_ok=True)
    catalog, summaries = [], {}
    for db, table, field, value in [
        ('sales', 'Orders', 'Status', 'shipped'),
        ('media', 'Films', 'Title', 'Morning'),
        ('transit', 'Stations', 'City', 'Oxford'),
        ('library', 'Books', 'Author', 'Chen'),
        ('sports', 'Teams', 'Club', 'Harriers'),
    ]:
        catalog.append(dict(db_id=db, table_names=[table],
                            column_names=[[-1,'*'], [0,'Id'], [0,field]],
                            column_types=['','int','text'],
                            column_descriptions=['','Unique identifier',field],
                            primary_keys=[1], foreign_keys=[],
                            sample_rows={table:[{'Id':1, field:value}]}))
        summaries[db] = f'Database: {db}\nTables: {table} (Id, {field})'
        path = sql / f'{db}.sqlite'
        if not path.exists():
            connection = sqlite3.connect(path)
            try:
                with connection:
                    connection.execute(f'CREATE TABLE "{table}" (Id INTEGER PRIMARY KEY, "{field}" TEXT)')
                    connection.execute(f'INSERT INTO "{table}" VALUES (1, ?)', (value,))
            finally:
                connection.close()
    for name, rows in [('db_info', catalog), ('summaries', summaries),
                       ('questions',[dict(id='example-1', question='Which orders have shipped?')])]:
        target = root / f'{name}.json'
        if not target.exists():
            target.write_text(json.dumps(rows, indent=2)+'\n', encoding='utf-8')
    print(root)


if __name__ == '__main__':
    main()
