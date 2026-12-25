"""Full-schema cache used by the Single-Prompt baseline."""
from __future__ import annotations

from typing import Any

from tool.render_tools import SchemaTextRenderer
from tool.tools import load_column_records_from_db_info


class DbInfoSchemaStore:
    def __init__(
        self,
        db_info_index: dict[str, dict[str, Any]],
        renderer: SchemaTextRenderer,
        knowledge=None,
    ) -> None:
        from tool.knowledge import database_hints
        self.hints = database_hints(knowledge)
        self.db_info_index = db_info_index
        self.renderer = renderer
        self._column_record_cache: dict[str, list[dict[str, Any]]] = {}
        self._key_metadata_cache: dict[str, tuple[bool, bool]] = {}
        self._full_schema_text_cache: dict[str, str] = {}

    def get_column_records(self, db_id: str) -> list[dict[str, Any]]:
        if db_id not in self._column_record_cache:
            try:
                records = load_column_records_from_db_info(
                    predict_db_id=db_id,
                    db_info_index=self.db_info_index,
                )
            except FileNotFoundError:
                records = []
            self._column_record_cache[db_id] = records
        return list(self._column_record_cache[db_id])

    def get_key_metadata_flags(self, db_id: str) -> tuple[bool, bool]:
        if db_id not in self._key_metadata_cache:
            db_entry = self.db_info_index.get(db_id) or {}
            self._key_metadata_cache[db_id] = (
                "primary_keys" in db_entry,
                "foreign_keys" in db_entry,
            )
        return self._key_metadata_cache[db_id]

    def render_schema_text(
        self,
        db_id: str,
        column_records: list[dict[str, Any]],
    ) -> str:
        primary_keys_available, foreign_keys_available = self.get_key_metadata_flags(db_id)
        from tool.knowledge import with_hint
        text = self.renderer.render_selected_database_text(
            db_id=db_id,
            column_records=column_records,
            primary_keys_available=primary_keys_available,
            foreign_keys_available=foreign_keys_available,
        )

        return with_hint(text, self.hints.get(db_id))

    def get_full_schema_text(self, db_id: str) -> str:
        if db_id not in self._full_schema_text_cache:
            self._full_schema_text_cache[db_id] = self.render_schema_text(
                db_id=db_id,
                column_records=self.get_column_records(db_id),
            )
        return self._full_schema_text_cache[db_id]
