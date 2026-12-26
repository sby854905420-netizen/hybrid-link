"""SQLGlot expression names and native built-ins are separate, positive lists."""
from sqlglot import exp


def names(text):
    return frozenset(text.split())


# These names come from Func.sql_name(), including SQLGlot's internal operators.
# Do not interpret them as permission to invoke a same-named user function.
_COMMON = names("""
abs and avg case cast ceil ceiling chr coalesce collate concat concat_ws count cume_dist
current_date current_time current_timestamp date dense_rank exp first_value floor
group_concat if lag last_value lead length ln log log10 lower ltrim max min mod not
nth_value ntile nullif or percent_rank power rand rank replace round row_number
rtrim sign sqrt str_position substring sum time_to_str trim ts_or_ds_to_date
ts_or_ds_to_timestamp upper json_extract json_extract_scalar
""")
_ANALYTICS = names("""
acos asin atan atan2 cos cot degrees pi radians sin tan trunc
corr covar_pop covar_samp percentile_cont percentile_disc regr_avgx regr_avgy
regr_count regr_intercept regr_r2 regr_slope regr_sxx regr_sxy regr_syy
stddev stddev_pop stddev_samp variance var_pop var_samp
array array_agg array_concat array_contains array_remove array_size array_to_string pad
date_add date_diff date_part date_sub date_trunc datediff day extract greatest
grouping initcap least left logical_and logical_or minute month hour regexp_like regexp_extract
regexp_i_like regexp_replace right second split_part str_to_date str_to_time
time_to_unix timestamp timestamp_trunc to_char to_date translate try_cast
unix_to_time week year
""")
_TYPED = {
    "sqlite": _COMMON | names("""
        acos asin atan atan2 cos degrees hex julianday pi radians sin strftime tan
        time typeof unicode unixepoch format json_array json_array_length json_type
        json_valid json_quote j_s_o_n_object j_s_o_n_object_agg j_s_o_n_array_agg
    """),
    "postgres": _COMMON | _ANALYTICS | names("""
        array_contains_all array_overlaps explode format jsonb_contains jsonb_exists
        jsonb_extract jsonb_extract_scalar j_s_o_n_b_contains_all_top_keys
        j_s_o_n_b_contains_any_top_keys j_s_o_n_b_object_agg json_object_agg
        j_s_o_n_object_agg j_s_o_n_array_agg make_date mode split string_to_array
        to_number unnest width_bucket
    """),
    "snowflake": _COMMON | _ANALYTICS | names("""
        approx_distinct arg_max arg_min count_if date_from_parts dateadd div0 explode
        generate_series generator median parse_json seq4 split st_distance st_point
        day_of_week day_of_month day_of_year last_day object_agg
        struct timestampdiff to_double to_number to_variant to_varchar
    """),
}

# SQLite also reports the native spelling through SQLITE_FUNCTION at execution.
SQLITE_BUILTINS = names("""
abs acos asin atan atan2 avg ceil ceiling char coalesce concat concat_ws cos count
cume_dist current_date current_time current_timestamp date datetime degrees dense_rank
exp first_value floor format glob group_concat hex if ifnull iif instr julianday
lag last_value lead length like ln log log10 log2 lower ltrim max min mod nth_value
ntile nullif percent_rank pi pow power printf quote radians random rank replace round
row_number rtrim sign sin sqrt strftime string_agg substr substring sum tan time
timediff total trim trunc typeof unicode unixepoch upper
json json_array json_array_length json_extract json_group_array json_group_object
json_object json_quote json_type json_valid -> ->>
""")

# Only these unqualified set-returning calls may act as implicit lateral sources.
# Their output columns are derived values, never additional physical tables.
PG_ROW_FUNCTIONS = {
    **{f"{kind}_each{suffix}": ("key", "value")
       for kind in ("json", "jsonb") for suffix in ("", "_text")},
    **{f"{kind}_array_elements{suffix}": ("value",)
       for kind in ("json", "jsonb") for suffix in ("", "_text")},
    "jsonb_object_keys": ("jsonb_object_keys",),
    "json_object_keys": ("json_object_keys",),
    "jsonb_path_query": ("jsonb_path_query",),
    "regexp_split_to_table": ("regexp_split_to_table",),
    "regexp_matches": ("regexp_matches",),
}

_NATIVE = {
    "sqlite": SQLITE_BUILTINS,
    "postgres": names("""
        age btrim cardinality char_length character_length date_part date_trunc
        json_agg json_array_length json_build_array json_build_object json_extract_path
        json_extract_path_text json_typeof jsonb_agg jsonb_array_length jsonb_build_array
        jsonb_build_object jsonb_extract_path jsonb_extract_path_text jsonb_path_exists
        jsonb_path_query_first jsonb_strip_nulls jsonb_typeof
        make_date regexp_match regexp_split_to_array row row_to_json to_json to_jsonb
        string_agg strpos ltrim rtrim array_length array_lower array_upper
    """) | frozenset(PG_ROW_FUNCTIONS),
    "snowflake": names("""
        div0 div0null get get_path iff nvl nvl2 seq4 split_to_table to_number
        to_timestamp to_timestamp_ntz to_timestamp_ltz to_timestamp_tz
        try_to_timestamp try_to_timestamp_ntz try_to_timestamp_ltz try_to_timestamp_tz
        try_to_date try_to_number try_parse_json to_varchar to_double timestampdiff
        st_area st_centroid st_collect st_contains st_distance st_dwithin
        st_geogfromwkb st_geographyfromwkb st_intersection st_intersects st_length
        st_point st_union_agg st_within st_x st_y
    """),
}


def function_name(node):
    return (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()


def permitted(node, dialect):
    if isinstance(node, exp.Exists):
        return True  # Its subquery is checked as a separate scope.
    approved = _NATIVE if isinstance(node, exp.Anonymous) else _TYPED
    return function_name(node) in approved[dialect]
