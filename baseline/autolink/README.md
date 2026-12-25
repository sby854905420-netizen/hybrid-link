# AutoLink · Cross-DB

Ziyang Wang et al., [AutoLink: Autonomous Schema Exploration and Expansion for Scalable Schema Linking in Text-to-SQL at Scale](https://arxiv.org/abs/2511.17190). [Author code](https://github.com/wzy416/AutoLink/tree/26c723158445d5c831290315c9a93ba76eb5bd0e) at revision `26c723158445d5c831290315c9a93ba76eb5bd0e`.

This study adapts the original within-database procedure to a shared cross-database index. It retrieves 100 initial columns, applies the key expansion rule, adds up to three columns per schema retrieval action and permits up to ten turns. SQL exploration is read-only. A single database decision is undefined, so LA is unavailable. Spider2-Snow was excluded because read-only Snowflake access was unavailable.

[Adapter](adapter.py), [cross-database implementation](q4_agents.py) and [database access](database/) from `MDBLink/baseline/autolink/` and `MDBLink/baseline/q4_agents.py`. [Shared retrieval](../../tool/agent_retrieval.py)
