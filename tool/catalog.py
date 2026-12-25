def physical(db):
    for i, (tid, name) in enumerate(db["column_names"]):
        if (tid, name) == (-1, "*"):
            continue
        if not 0 <= tid < len(db["table_names"]):
            raise ValueError("Invalid table index")
        yield i, db["table_names"][tid], name
