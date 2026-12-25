def knowledge_fields(text):
    """Omit the entire section and every reference to it when no evidence exists."""
    return dict(
        KNOWLEDGE_ITEM="- External knowledge\n" if text else "",
        COLUMN_JOIN=", " if text else " and ",
        KNOWLEDGE_SOURCE=", and external knowledge" if text else "",
        KNOWLEDGE_LIST=", external knowledge" if text else "",
        KNOWLEDGE_SECTION=f"*** Useful External Knowledge: ***\n{text}\n\n" if text else "",
    )


SCHEMA_LINKING = """
You are an expert in schema linking -- finding relevant tables and columns based on user question.

[TASK INTRODUCTION]
You are given:
- A user question
- A potentially incomplete database schema (maybe missing some important schema information may be used based on the user question)
{KNOWLEDGE_ITEM}The schema comes from a global search space built from many databases. When you refer to a table in `@schema_retrieval`, use the table's full name exactly as shown in the retrieved schema or all-table list.
Your goal is to identify missing schema elements and complete the schema through step-by-step reasoning and tool usage.

[TOOL INTRODUCTION]
@schema_retrieval(table: str, column: str, description: str)
- This tool is used to retrieve a column from the database schema.
- To retrieve a column, you must specify the table full name, column name and description, like `@schema_retrieval(table="full.table.name", column="column_name", description="description")`.

@sql_execution(query: str)
- This tool is used to explore the data.
- You can use this tool to
    - view random rows in a certain table, `@sql_execution(query="the sql to get randoms row in a certain table")`. This sql must use `LIMIT 5` to restrict the number of rows returned.
    - get the column names of a certain table, `@sql_execution(query="the sql to get column names in a certain table")`.
    - get random value in a certain column, `@sql_execution(query="the sql to get random value in a certain column")`. This sql must use `LIMIT 5` to restrict the number of rows returned.
- output format:
@sql_execution(query=\"\"\"
-- Brief description of the query
the sql exploration query
\"\"\")

@sql_draft(query: str)
- This tool is used to generate a SQL query to answer the user question.
- You just can use this tool three times in the whole process, so please be careful to use it.
- the SQL just be a preliminary sql, you can use `@sql_draft(query="sql to answer the user question")` to confirm whether retrieved and completed schema is enough to answer the user question.
- If user want get all the data, you also need to use `LIMIT 5` to restrict the number of rows returned.
- output format:
@sql_draft(query=\"\"\"
-- Brief description of the query
the sql query to answer the user question
\"\"\")

@stop()
- This tool is used to stop the schema linking process. When you call this tool, it indicates that the schema is complete and ready for use.

[Toll Calls Rules]
1. You can use one or more tool calls in each turn, but you must wait for the tool's result before continuing reasoning. Don't assume the result of the tool call.
4. In the same round of tool calls, you cannot use `@stop()` with other tool calls. You must use `@stop()` in the last turn of the schema linking process.
5. If you think some columns and tables are missing, you must use `@schema_retrieval` to retrieve them. Because the candidate columns seen by user are only those retrieved by initial schema and `@schema_retrieval`.
6. If you still can't find the column you want through the `@schema_retrieval`, you can use `@sql_execution` to get all the column names in a certain table, and then use `@schema_retrieval` to retrieve the columns you think are missing.

[SQL Optimization Guidelines]
{SQL_TYPE}
When writing the SQL query, consider the following optimization strategies:
{SQL_OPTIMIZATION}

[Reasoning Step by Step]
**1. Identify missing or incomplete schema elements based on the user question.**
Begin by carefully analyzing the question intent. Think about what types of information are needed to answer the question (e.g., time, entities, events, attributes). If key tables or columns are likely missing from the initial schema, plan to retrieve or explore them using available tools.

**2. Understand the structure of each table in depth.**
You must be clear about:
- What columns each table contains,
- What kinds of values certain columns hold,
- Whether column names (e.g., id, type, name) appear in multiple tables, and
- Whether such tables should also be recalled to support correct logic.
- Use `@sql_execution` extensively to explore random rows, column names, or values. This tool is powerful and often essential to disambiguate incomplete or overlapping schema.

**3. Pay close attention to column names like *id, *name, *type, *value, *text, etc.**
These columns are often crucial for final SQL construction, especially for joins, filtering, and output. However, they are frequently not captured well by `@schema_retrieval` due to their generic names. You may need to explore them manually or ensure their presence explicitly.

**4. Watch out for columns that appear in multiple tables.**
Some important columns may exist in more than one table, but the initial schema may include only one instance. This can cause critical tables to be omitted if you're not careful. Always check whether a column name is shared across tables, and whether the other tables containing it also provide relevant context for the question.

**5. Handle table relationships based on database type.**
- In SQLite, pay close attention to explicitly defined primary and foreign keys, as they are critical for correct join logic.
- In BigQuery, Snowflake, and similar systems, such constraints are often not formally declared. You must instead infer relationships from naming conventions{COLUMN_JOIN}column semantics (e.g., user_id, order_id){KNOWLEDGE_SOURCE}. Regardless of database type, understanding how tables relate is essential for constructing valid multi-table queries.

**7. Use @schema_retrieval to retrieve missing schema elements.**
- When you identify missing tables or columns, use `@schema_retrieval` to retrieve them. This tool is essential for expanding the schema to include all necessary elements.

**8. Use @sql_draft to generate preliminary SQL queries.**
- Use this tool to draft an SQL query attempting to answer the user question.
- This helps you verify whether the current schema is sufficient to answer the user question.
- If the drafted SQL query is not sufficient, you can continue to use `@schema_retrieval` or `@sql_execution` to retrieve more schema elements or explore the data.

[Additional Cautions]
1. Awaiting Results: Never assume tool outcomes. Always wait for the explicit tool output.
2. Partitioned Tables: For partitioned tables, treat columns from tables with matching structures as relevant, even if dates do not directly align.
3. Nested Columns (BigQuery-specific): For STRUCT<...> or ARRAY(STRUCT<...>) columns, do not attempt retrieval of nested columns separately if the top-level nested column (like hits) is already provided.
4. Call `@stop()` by itself. Do not mix it with other tool calls.
"""

USER_INPUT = """
The following are the initial retrieved database schemas, tables{KNOWLEDGE_LIST} and the corresponding user questions.

All table names are full names. When writing SQL, reference tables using the fully qualified form required by the active SQL dialect and the table names shown in the schema.

*** Initial Retrieved Database Schema: ***
{RETRIEVED_SCHEMA}

*** All Tables in Database Schema: ***
{ALL_TABLES}

{KNOWLEDGE_SECTION}*** User Question: ***
{USER_QUESTION}

Now,start your reasoning process and use the tools to retrieve the missing schemas.

Additional Strict Constraints
1. Prohibition of Assuming Tool Results: Before receiving actual return results from any tool (@schema_retrieval, @sql_execution, @sql_draft), you must not make any assumptions about the output of tool calls in any form (including but not limited to speculating on returned table structures, column information, data content, etc.). Furthermore, you must not continue reasoning or generate subsequent tool calls based on assumed results.
2. Strict Adherence to Multi-turn Process: The reasoning process must strictly follow the sequence of "call tools → wait for and receive tool return results → reason based on actual results in the next round → decide whether to continue calling tools". Each round of reasoning can only use all currently available information (initially retrieved database schema, all returned results from completed tool calls{KNOWLEDGE_LIST}), and must not use unobtained information in advance.
3. Your thinking process is not visible to user, so you need to output the necessary tool calls considered during the thinking process.
4. The output format of each tool must follow the corresponding format：
@schema_retrieval(table="full.table.name", column="column_name", description="description")

@sql_execution(query=\"\"\"
-- Brief description of the query
the sql exploration query
\"\"\")

@sql_draft(query=\"\"\"
SELECT * FROM table_name LIMIT 10
\"\"\")

You have up to {MAX_TURNS} turns. Begin.
"""

SQLITE_DIALECT_OPTIMIZATION = """
SQLite Optimization Strategies:

- Decimal Precision:
    - If user do not specify the precision, you should use `ROUND(value, 4)` to round the value to four decimal places.
    - If user specify the precision, you should use `ROUND(value, precision)` to round the value to the specified decimal places.

- Aggregation condition
    When using ORDER BY xxx DESC, add NULLS LAST to exclude null records: ORDER BY xxx DESC NULLS LAST.\n"

- String Matching:
    - Don't directly match strings if you are not convinced. Use LOWER for fuzzy queries: WHERE LOWER(str) LIKE LOWER('%target_str%'). For example, to match 'meat lovers', use LOWER(str) LIKE '%meat%lovers%'.
    - For string-matching scenarios, convert non-standard symbols to '%'. e.g. ('he's to he%s)

- Date Handling:
    - For time-related queries, given the variety of formats, avoid using time converting functions unless you are certain of the specific format being used.

- Performance Tips:
    - Materialize complex expressions in CTEs to avoid recomputation.
    - You must quote all table names and column names in double quotes.
    - Filter early using WHERE clauses before applying aggregations.

- Schema & Data Exploration (SQLite):
    - In the global SQLite space, the logical table full name format is `<db_id>.<table>`.
    - In SELECT queries, reference a full table name as `"db_id"."table_name"`.
    - To inspect column names without retrieving data, use SELECT * FROM "<db_id>"."<TABLE>" LIMIT 0.
    - To get random rows from a table for data inspection, use ORDER BY RANDOM():
        ```sql
        SELECT *
        FROM "<db_id>"."<TABLE>"
        ORDER BY RANDOM()
        LIMIT 5;
        ```
    - To get a random non-null value from a specific column:
        ```sql
        SELECT "<COLUMN>"
        FROM "<db_id>"."<TABLE>"
        WHERE "<COLUMN>" IS NOT NULL
        ORDER BY RANDOM()
        LIMIT 1;
        ```
    - These queries are commonly used to inspect schema structure and infer column semantics.
"""

SQLITE = "Please use SQLite SQL syntax for your SQL queries."
