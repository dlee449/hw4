import os, re

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from transformers import T5TokenizerFast
import torch

from prompting import create_prompt

PAD_IDX = 0

ORDINAL_MAP = {
    1: 'first',
    2: 'second',
    3: 'third',
    4: 'fourth',
    5: 'fifth',
    6: 'sixth',
    7: 'seventh',
}
ORDINAL_TO_NUM = {v: k for k, v in ORDINAL_MAP.items()}
NUM_PREFIX = 'num-'

def sql_to_natural_language(sql):
    """
    Convert SQL operators and syntax to natural language and lowercase everything.
    Also add space before opening parentheses for consistent tokenization.

    Examples:
        SELECT -> select
        <= -> at least
        >= -> at most
        = -> equal
        =( -> = (
    """
    # Add space before opening parentheses (e.g., "=(" -> "= (")
    sql = re.sub(r'([^\s])\(', r'\1 (', sql)

    # Convert operators to natural language BEFORE lowercasing
    # Order matters - do multi-character operators first
    sql = sql.replace('<=', ' at least ')
    sql = sql.replace('>=', ' at most ')
    sql = sql.replace('=', ' equal ')

    # Lowercase everything
    sql = sql.lower()

    # Normalize whitespace
    sql = ' '.join(sql.split())

    return sql

def natural_language_to_sql(text):
    """
    Convert natural language operators back to SQL operators and uppercase SQL keywords.
    Also uppercase anything between single quotes.
    """
    # Normalize quotes before uppercase conversion
    text = text.replace('‘', "'").replace('’', "'").replace('`', "'")

    # Convert natural language operators back to SQL (case-insensitive)
    text = re.sub(r'\bat least\b', '<=', text, flags=re.IGNORECASE)
    text = re.sub(r'\bat most\b', '>=', text, flags=re.IGNORECASE)
    text = re.sub(r'\bgreater than or equal to\b', '<=', text, flags=re.IGNORECASE)
    text = re.sub(r'(?i)(?<!\w)less than or equal to(?!\w)', '>=', text)
    text = re.sub(r'\bat most\b', '>=', text, flags=re.IGNORECASE)
    text = re.sub(r'\bless than\b', '<', text, flags=re.IGNORECASE)
    text = re.sub(r'\bgreater than\b', '>', text, flags=re.IGNORECASE)
    text = re.sub(r'\bequals?\b', '=', text, flags=re.IGNORECASE)  # Match both "equal" and "equals"

    # Fix accidentally decoded foreign-language conjunctions
    text = re.sub(r'\bund\b', 'AND', text, flags=re.IGNORECASE)

    # SQL keywords to uppercase (based on frequency in training data)
    sql_keywords = [
        'and', 'select', 'from', 'where', 'distinct', 'between',
        'or', 'not', 'is', 'null', 'like', 'group', 'by', 'as', 'all',
        'min', 'max'
    ]

    # Uppercase SQL keywords (whole words only, but NOT after a dot which indicates column names)
    for keyword in sql_keywords:
        text = re.sub(rf'(?<!\.)(\b{keyword}\b)', lambda m: m.group(1).upper(), text, flags=re.IGNORECASE)

    # Uppercase anything between quotes (handle single, double, backtick, curly quotes)
    def replace_quotes(match):
        if match.group(1):  # straight quote pair
            quote_char = match.group(1)
            content = match.group(2).upper()
            return quote_char + content + quote_char
        else:  # curly quotes ‘ … ’
            content = match.group(3).upper()
            return '‘' + content + '’'

    quote_pattern = re.compile(r"(['\"`])([^'\"`]*?)\1|‘([^’]*)’")
    text = quote_pattern.sub(replace_quotes, text)

    return text

def remove_table_declarations(sql):
    """
    Remove table declarations from SQL, keeping only aliases.
    This reduces redundancy and simplifies the learning task.

    Examples:
        FROM flight flight_1 -> FROM flight_1
        , airport_service airport_service_1 -> , airport_service_1
        FROM date_day date_day_1 -> FROM date_day_1
    """
    # Pattern: "FROM <table_name> <table_name>_<number>"  -> "FROM <table_name>_<number>"
    # Match table name followed by same name with underscore and number
    sql = re.sub(r'\bFROM\s+([a-z_]+)\s+\1_(\d+)', r'FROM \1_\2', sql, flags=re.IGNORECASE)

    # Pattern: ", <table_name> <table_name>_<number>" -> ", <table_name>_<number>"
    sql = re.sub(r',\s+([a-z_]+)\s+\1_(\d+)', r', \1_\2', sql, flags=re.IGNORECASE)

    return sql


def strip_unnecessary(sql):
    """Remove redundant `AND 1 = 1` and standalone `WHERE 1 = 1` clauses."""
    # Handle `WHERE 1 = 1 AND` by collapsing to just `WHERE`
    sql = re.sub(r'\bWHERE\s+1\s*=\s*1\s+AND\b', 'WHERE', sql, flags=re.IGNORECASE)
    sql = re.sub(r'\bAND\s+1\s*=\s*1\b', '', sql, flags=re.IGNORECASE)
    sql = re.sub(r'\bWHERE\s+1\s*=\s*1\b', '', sql, flags=re.IGNORECASE)
    sql = re.sub(r'\s{2,}', ' ', sql)
    return sql.strip()

def collapse_repeating_underscores(sql):
    """Collapse consecutive underscores so identifiers stay well-formed."""
    return re.sub(r'_+', '_', sql)

def aliases_to_ordinals(sql):
    """
    Replace numbered aliases with ordinal prefix, keeping underscores in base name.
    Also simplifies airport_service to airport.

    Strategy: For patterns like "table_name_1", replace with "ordinal_table_name" (remove _1, add ordinal_).
              For airport_service, simplify to airport.

    Examples:
        flight_1 -> first_flight
        airport_service_2 -> second_airport (simplified!)
        airport_service_1.airport_code -> first_airport.airport_code
        round_trip_cost -> round_trip_cost (unchanged)
    """

    def alias_to_ordinal(match):
        full_text = match.group(0)  # e.g., "airport_service_1"

        # Split from the RIGHT to get the last underscore + number
        parts = full_text.rsplit('_', 1)

        if len(parts) != 2:
            return full_text

        base = parts[0]  # e.g., "airport_service"
        num_str = parts[1]  # e.g., "1"

        try:
            num_int = int(num_str)
        except ValueError:
            return full_text

        # Simplify airport_service to airport
        if base == 'airport_service':
            base = 'airport'

        ordinal = ORDINAL_MAP.get(num_int)
        if ordinal is not None:
            # Replace _1 with ordinal prefix: "airport_service_1" -> "first_airport"
            return f"{ordinal}_{base}"
        # For large numbers, keep original format
        return full_text

    # Convert alias suffixes to ordinal phrasing (e.g., table_name_1 -> first_table_name)
    sql = re.sub(r'\b([a-z0-9_]+)_(\d+)\b', alias_to_ordinal, sql)

    return collapse_repeating_underscores(sql)


def encode_numbers(sql):
    """Convert standalone numeric literals to num-<digit>-<digit> placeholders."""
    pattern = re.compile(r"(?<![A-Za-z0-9_'])\b\d+\b(?![A-Za-z0-9_'])")

    def repl(match):
        digits = '-'.join(match.group(0))
        return f"{NUM_PREFIX}{digits}"

    return pattern.sub(repl, sql)


def decode_numbers(sql):
    """Convert num-<digit>-<digit> placeholders back to integers."""
    def repl(match):
        digits = match.group(1).split('-')
        return ''.join(digits)

    return re.sub(rf"{NUM_PREFIX}(\d(?:-\d)*)", repl, sql)


def balance_parentheses(sql):
    """Best-effort fix for unmatched parentheses while closing near clause boundaries."""

    def is_keyword(text, idx, keyword):
        end = idx + len(keyword)
        if end > len(text):
            return False
        if text[idx:end].lower() != keyword.lower():
            return False
        prev = text[idx-1] if idx > 0 else ' '
        nxt = text[end] if end < len(text) else ' '
        if prev.isalnum() or prev == '_':
            return False
        if nxt.isalnum() or nxt == '_':
            return False
        return True

    def last_non_space_char(buffer):
        for token in reversed(buffer):
            for ch in reversed(token):
                if not ch.isspace():
                    return ch
        return ''

    def close_before_keyword(buffer, stack):
        while stack and last_non_space_char(buffer) not in (')', ''):
            buffer.append(' ) ')
            stack.pop()

    def previous_alpha_word(text, idx):
        j = idx - 1
        while j >= 0 and text[j].isspace():
            j -= 1
        while j >= 0 and not text[j].isalpha():
            j -= 1
        end = j
        while j >= 0 and text[j].isalpha():
            j -= 1
        if end < 0:
            return ''
        return text[j+1:end+1].lower()

    result = []
    stack = []
    i = 0
    n = len(sql)

    while i < n:
        ch = sql[i]
        if ch == '(':
            stack.append('(')
            result.append(ch)
            i += 1
        elif ch == ')':
            if stack:
                stack.pop()
                result.append(ch)
            i += 1
        elif is_keyword(sql, i, 'AND') or is_keyword(sql, i, 'OR'):
            keyword = sql[i:i+3]
            prev_word = previous_alpha_word(sql, i)
            if keyword.lower() == 'and' and prev_word == 'between':
                result.append(keyword)
                i += 3
                continue

            close_before_keyword(result, stack)
            result.append(keyword)
            i += 3
        else:
            result.append(ch)
            i += 1

    while stack:
        result.append(' ) ')
        stack.pop()

    balanced = ''.join(result)
    return collapse_extra_parentheses(balanced)


def collapse_extra_parentheses(sql):
    """Collapse redundant double parentheses like (( ... )) that slip through generation."""
    prev = None
    # Iterate until no further reductions happen
    while prev != sql:
        prev = sql
        sql = re.sub(r'\(\s*\(', '(', sql)
        sql = re.sub(r'\)\s*\)', ')', sql)
    return sql


def normalize_quotes(sql):
    """Replace backticks with standard single quotes."""
    return sql.replace('`', "'").replace('’', "'").replace('‘', "'")

def remove_unused_tables(sql):
    """
    Remove table declarations that are not referenced in the WHERE clause.
    This fixes the Cartesian product issue when model generates unused tables.

    Examples:
        FROM flight_1 , city_1 , city_2 WHERE flight_1.x = city_1.y
        -> FROM flight_1 , city_1 WHERE flight_1.x = city_1.y
        (city_2 removed because it's not in WHERE clause)
    """
    # Extract FROM clause
    from_match = re.search(r'\bFROM\s+(.*?)\s+WHERE\b', sql, re.IGNORECASE)
    if not from_match:
        return sql  # No WHERE clause, can't determine usage

    from_clause = from_match.group(1)

    # Extract WHERE clause (everything after WHERE)
    where_match = re.search(r'\bWHERE\s+(.*)', sql, re.IGNORECASE | re.DOTALL)
    if not where_match:
        return sql

    where_clause = where_match.group(1)

    # Parse table declarations: "table_name table_alias" or just "table_alias"
    # Pattern matches: "table_name table_alias_number" or standalone "table_alias_number"
    table_decls = re.findall(r'([a-z_]+)\s+([a-z_]+_\d+)|([a-z_]+_\d+)', from_clause, re.IGNORECASE)

    # Flatten and get unique aliases
    declared_aliases = set()
    table_info = {}  # alias -> (table_name, alias) or (alias,)

    for match in table_decls:
        if match[0] and match[1]:  # table_name table_alias pattern
            alias = match[1]
            table_info[alias] = (match[0], alias)
            declared_aliases.add(alias)
        elif match[2]:  # standalone alias pattern
            alias = match[2]
            table_info[alias] = (alias,)
            declared_aliases.add(alias)

    # Find which aliases are actually used in WHERE clause
    used_aliases = set()
    for alias in declared_aliases:
        # Check if alias appears in WHERE clause (as "alias." for column references)
        if re.search(rf'\b{re.escape(alias)}\.', where_clause, re.IGNORECASE):
            used_aliases.add(alias)

    # Rebuild FROM clause with only used tables
    unused_aliases = declared_aliases - used_aliases

    if not unused_aliases:
        return sql  # All tables are used, no changes needed

    # Remove unused table declarations from FROM clause
    new_from_clause = from_clause
    for alias in unused_aliases:
        if alias in table_info:
            if len(table_info[alias]) == 2:  # table_name alias pattern
                table_name, alias_name = table_info[alias]
                # Remove "table_name alias_name" with optional comma
                new_from_clause = re.sub(
                    rf',\s*{re.escape(table_name)}\s+{re.escape(alias_name)}\b',
                    '',
                    new_from_clause,
                    flags=re.IGNORECASE
                )
                new_from_clause = re.sub(
                    rf'\b{re.escape(table_name)}\s+{re.escape(alias_name)}\s*,',
                    '',
                    new_from_clause,
                    flags=re.IGNORECASE
                )
            else:  # standalone alias pattern
                # Remove "alias_name" with optional comma
                new_from_clause = re.sub(
                    rf',\s*{re.escape(alias)}\b',
                    '',
                    new_from_clause,
                    flags=re.IGNORECASE
                )
                new_from_clause = re.sub(
                    rf'\b{re.escape(alias)}\s*,',
                    '',
                    new_from_clause,
                    flags=re.IGNORECASE
                )

    # Rebuild SQL with cleaned FROM clause
    sql = re.sub(
        r'\bFROM\s+(.*?)\s+WHERE\b',
        f'FROM {new_from_clause.strip()} WHERE',
        sql,
        flags=re.IGNORECASE
    )

    return sql


def pre_restore_cleanup(sql):
    """Normalize surface forms before converting spaces back to underscores."""
    # Ensure tokens are separated by a single space so alias parsing stays stable
    sql = ' '.join(sql.strip().split())

    # Normalize excited/question punctuation so downstream parsers see periods
    sql = re.sub(r'[!?]', '.', sql)

    # Canonicalize a few common model mistakes before alias restoration
    replacements = {
        'flighted': 'flight',
        'coding': 'code',
        'ity': 'city',
    }
    pattern = re.compile(r'\b(' + '|'.join(re.escape(k) for k in replacements.keys()) + r')\b', re.IGNORECASE)

    def repl(match):
        return replacements[match.group(0).lower()]

    sql = pattern.sub(repl, sql)

    # Handle identifiers with underscores that the word boundary pattern misses
    # Fix: flighted_ -> flight_ (e.g., flighted_id -> flight_id)
    sql = re.sub(r'\bflighted_', 'flight_', sql, flags=re.IGNORECASE)

    # Fix: _coding -> _code (e.g., city_coding -> city_code)
    sql = re.sub(r'(?i)_coding\b', '_code', sql)
    sql = re.sub(r'_coding_', '_code_', sql)

    # Merge hallucinated splits like "ve gas" back into single tokens
    sql = re.sub(r'\bve\s+gas\b', 'vegas', sql, flags=re.IGNORECASE)

    # Remove stray commas after the WHERE clause and normalize OR groupings
    where_match = re.search(r'\bwhere\b', sql, flags=re.IGNORECASE)
    if where_match:
        start = where_match.start()
        before = sql[:start]
        after = sql[start:]
        # Convert comma-separated conditions into AND-separated ones without corrupting identifiers
        after = re.sub(r'\s*,\s*', ' and ', after)
        after = parenthesize_where_or_clauses(after)
        sql = before + after

    # Replace leftover dashes with underscores so identifiers stay valid
    sql = sql.replace('-', '_')

    # Remove spaces that accidentally split identifiers (e.g., city_ code -> city_code)
    sql = re.sub(r'_\s+', '_', sql)
    sql = re.sub(r'\s+_', '_', sql)

    # Remove parenthesis before period (e.g., fare_1).cost -> fare_1.cost)
    sql = re.sub(r'\)\.', '.', sql)

    # Remove "and" from middle of identifiers (e.g., flightand_1 -> flight_1)
    # This can happen when commas are replaced with "and" in the WHERE clause
    sql = re.sub(r'([a-z0-9_]+)\s*and_(\d)', r'\1_\2', sql, flags=re.IGNORECASE)

    # Collapse whitespace once more after cleanups
    return ' '.join(sql.split())


def parenthesize_where_or_clauses(where_segment):
    """Wrap OR clauses inside WHERE with parentheses to preserve precedence."""
    match = re.match(r'(?i)where\b', where_segment)
    if not match:
        return where_segment

    keyword = where_segment[:match.end()]
    rest = where_segment[match.end():].strip()

    if not rest:
        return where_segment

    # Separate trailing clauses like GROUP BY / ORDER BY to avoid wrapping them
    clause_match = re.search(r'(?i)\b(group|order|having|limit)\b', rest)
    tail = ''
    if clause_match:
        tail = rest[clause_match.start():]
        rest = rest[:clause_match.start()].strip()

    if not rest:
        rebuilt = f"{keyword}"
        if tail:
            rebuilt = f"{rebuilt} {tail.strip()}"
        return rebuilt

    def split_top_level_and(expr):
        tokens = []
        current = []
        depth = 0
        i = 0
        while i < len(expr):
            ch = expr[i]
            if ch == '(':
                depth += 1
                current.append(ch)
                i += 1
            elif ch == ')':
                depth = max(0, depth - 1)
                current.append(ch)
                i += 1
            elif depth == 0 and expr[i:i+3].lower() == 'and':
                prev_ok = i == 0 or not expr[i-1].isalnum()
                next_ok = i + 3 >= len(expr) or not expr[i+3].isalnum()
                if prev_ok and next_ok:
                    token = ''.join(current).strip()
                    if token:
                        tokens.append(token)
                    current = []
                    i += 3
                    continue
                current.append(ch)
                i += 1
            else:
                current.append(ch)
                i += 1
        token = ''.join(current).strip()
        if token:
            tokens.append(token)
        return tokens

    normalized_chunks = []
    for chunk in split_top_level_and(rest):
        if re.search(r'(?i)\bOR\b', chunk):
            stripped = chunk.strip()
            if not (stripped.startswith('(') and stripped.endswith(')')):
                chunk = f'({chunk.strip()})'
        normalized_chunks.append(chunk.strip())

    body = ' AND '.join(normalized_chunks)
    rebuilt = f"{keyword} {body}".strip()
    if tail:
        rebuilt = f"{rebuilt} {tail.strip()}"
    rebuilt = re.sub(r'\s+(?=\()', '', rebuilt)
    return rebuilt


def ordinals_to_aliases(sql):
    """
    Convert ordinal-prefixed identifiers back to numbered aliases.
    Also restores airport back to airport_service and runs cleanup needed
    before converting phrase tokens back into SQL identifiers.

    Examples:
        "first_flight" -> "flight_1"
        "second_airport" -> "airport_service_2" (restored!)
        "first_airport.airport_code" -> "airport_service_1.airport_code"
        "round_trip_cost" -> "round_trip_cost" (unchanged)
    """
    sql = pre_restore_cleanup(sql)

    # Convert ordinal_table_name back to table_name_number
    for ordinal_word, num in ORDINAL_TO_NUM.items():
        # Special case: restore airport to airport_service
        sql = re.sub(rf'\b{ordinal_word}_airport\b', rf'airport_service_{num}', sql, flags=re.IGNORECASE)

        # Match other "ordinal_rest_of_name" patterns and replace with "rest_of_name_number"
        # Skip airport since we handled it above
        sql = re.sub(rf'\b{ordinal_word}_(?!airport\b)([a-z_]+)\b', rf'\1_{num}', sql, flags=re.IGNORECASE)

    return sql


def restore_table_declarations(sql):
    """
    Restore table declarations from aliases.
    Any alias with "_<number>" gets duplicated as the table declaration.

    Handles multiple aliases of the same table (e.g., flight_1, flight_2, flight_3).

    Examples:
        FROM flight_1 -> FROM flight flight_1
        , airport_service_1 -> , airport_service airport_service_1
        , flight_2 -> , flight flight_2 (multiple aliases work!)
        FROM date_day_1 -> FROM date_day date_day_1
    """
    # Pattern: "FROM <table_name>_<number>" -> "FROM <table_name> <table_name>_<number>"
    # This works for the first table in FROM clause
    sql = re.sub(r'\bFROM\s+([a-z_]+)_(\d+)', r'FROM \1 \1_\2', sql, flags=re.IGNORECASE)

    # Pattern: ", <table_name>_<number>" -> ", <table_name> <table_name>_<number>"
    # This handles ALL subsequent tables, including multiple aliases of the same table
    # The regex captures table name (with potential underscores like airport_service)
    # and adds it before the alias
    sql = re.sub(r',\s+([a-z_]+)_(\d+)', r', \1 \1_\2', sql, flags=re.IGNORECASE)

    return sql



def create_tokenizer():
    """Create T5 tokenizer without special tokens"""
    tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
    # No special tokens - using natural language operators instead
    return tokenizer

class T5Dataset(Dataset):

    def __init__(self, data_folder, split, no_pp=False):
        '''
        T5 dataset with Question/Answer prompting format.

        Uses standard T5 tokenizer with special handling for SQL syntax.
        '''
        self.split = split
        self.data_folder = data_folder
        self.tokenizer = create_tokenizer()
        self.decoder_start_token = self.tokenizer.pad_token_id
        self.decoder_eos_token = self.tokenizer.eos_token_id
        self.no_pp = no_pp

        self.samples = self.process_data(data_folder, split)

    def process_data(self, data_folder, split):
        '''
        Data processing with Question/Answer prompting format.

        Encoder input: Few-shot prompt with Question/Answer format
        Decoder output: Preprocessed SQL with:
            - Table declarations removed (FROM flight flight_1 -> FROM flight_1)
            - Underscores replaced with spaces (flight_1 -> flight 1)
            - SQL operators converted to natural language (= -> equals, >= -> greater than or equal to)
            - All text lowercased
            - Spaces before parentheses for consistent tokenization
        '''
        nl_path = os.path.join(data_folder, f'{split}.nl')
        inputs = load_lines(nl_path)

        outputs = None
        if split != 'test':
            sql_path = os.path.join(data_folder, f'{split}.sql')
            outputs = load_lines(sql_path)

        processed = []

        for idx, nl_query in enumerate(inputs):
            # Create prompt using the create_prompt function (few-shot)
            # For no_pp mode, use zero-shot (k=0); otherwise default to two-shot (k=2)
            k = 0 if self.no_pp else 2
            encoder_text = create_prompt(nl_query, k)

            encoder_enc = self.tokenizer(
                encoder_text,
                add_special_tokens=True,
                max_length=512,
                truncation=True,
            )

            sample = {
                'encoder_ids': torch.tensor(encoder_enc['input_ids'], dtype=torch.long),
                'encoder_mask': torch.tensor(encoder_enc['attention_mask'], dtype=torch.long),
            }

            if outputs is not None:
                # Decoder output: plain SQL query
                sql = outputs[idx]
                # Simple normalization: collapse whitespace
                sql_clean = ' '.join(sql.strip().split())

                # Normalize repeated underscores before other preprocessing
                sql_clean = collapse_repeating_underscores(sql_clean)

                sql_clean = strip_unnecessary(sql_clean)

                # Remove redundant table declarations (keep only aliases)
                sql_clean = remove_table_declarations(sql_clean)

                # Replace underscores with spaces for better tokenization
                # DISABLED: Ordinal conversion causes sequences to exceed 512 tokens
                # sql_clean = aliases_to_ordinals(sql_clean)

                # Encode standalone numbers for stronger supervision
                sql_clean = encode_numbers(sql_clean)

                # Convert operators to natural language and lowercase
                sql_clean = sql_to_natural_language(sql_clean)

                decoder_enc = self.tokenizer(
                    sql_clean,
                    add_special_tokens=True,
                    max_length=512,
                    truncation=True,
                )

                target_ids = decoder_enc['input_ids']

                # Add EOS and shift right for standard T5 training (only when prompting is enabled)
                # When --no_pp is set, skip EOS and shifting for different training behavior
                if not self.no_pp:
                    if self.decoder_eos_token is not None and target_ids[-1] != self.decoder_eos_token:
                        target_ids.append(self.decoder_eos_token)

                    # Decoder inputs: shift right (start token + targets[:-1])
                    decoder_inputs = [self.decoder_start_token] + target_ids[:-1]
                    initial_token = self.decoder_start_token
                else:
                    # No-prompt mode: no EOS appending, no shifting
                    decoder_inputs = target_ids
                    initial_token = self.tokenizer.pad_token_id

                sample.update({
                    'decoder_inputs': torch.tensor(decoder_inputs, dtype=torch.long),
                    'decoder_targets': torch.tensor(target_ids, dtype=torch.long),
                    'initial_decoder_input': torch.tensor([initial_token], dtype=torch.long)
                })
            else:
                initial_token = self.decoder_start_token if not self.no_pp else self.tokenizer.pad_token_id
                sample['initial_decoder_input'] = torch.tensor([initial_token], dtype=torch.long)

            processed.append(sample)

        return processed

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def normal_collate_fn(batch):
    """Collation function for training/evaluation"""
    encoder_ids = [item['encoder_ids'] for item in batch]
    encoder_masks = [item['encoder_mask'] for item in batch]
    decoder_inputs = [item['decoder_inputs'] for item in batch]
    decoder_targets = [item['decoder_targets'] for item in batch]
    initial_decoder_inputs = [item['initial_decoder_input'] for item in batch]

    encoder_ids = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_masks = pad_sequence(encoder_masks, batch_first=True, padding_value=PAD_IDX)
    decoder_inputs = pad_sequence(decoder_inputs, batch_first=True, padding_value=PAD_IDX)
    decoder_targets = pad_sequence(decoder_targets, batch_first=True, padding_value=PAD_IDX)
    initial_decoder_inputs = torch.stack(initial_decoder_inputs)

    return encoder_ids, encoder_masks, decoder_inputs, decoder_targets, initial_decoder_inputs

def test_collate_fn(batch):
    """Collation function for test set"""
    encoder_ids = [item['encoder_ids'] for item in batch]
    encoder_masks = [item['encoder_mask'] for item in batch]
    initial_decoder_inputs = [item['initial_decoder_input'] for item in batch]

    encoder_ids = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_masks = pad_sequence(encoder_masks, batch_first=True, padding_value=PAD_IDX)
    initial_decoder_inputs = torch.stack(initial_decoder_inputs)

    return encoder_ids, encoder_masks, initial_decoder_inputs

def get_dataloader(batch_size, split, no_pp=False):
    """Get dataloader"""
    data_folder = 'data'
    dset = T5Dataset(data_folder, split, no_pp=no_pp)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size, no_pp=False):
    """Load all dataloaders"""
    train_loader = get_dataloader(batch_size, "train", no_pp=no_pp)
    dev_loader = get_dataloader(test_batch_size, "dev", no_pp=no_pp)
    test_loader = get_dataloader(test_batch_size, "test", no_pp=no_pp)

    return train_loader, dev_loader, test_loader

def load_lines(path):
    """Helper function to load lines from file"""
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines
