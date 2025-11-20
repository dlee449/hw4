import os
import json
import re


def read_schema(schema_path):
    '''
    Read the .schema file
    '''
    # NOTE: Currently unused placeholder; keep stubbed until prompting flow needs schema parsing.
    # TODO

def extract_sql_query(response):
    '''
    Extract the SQL query from the model's response
    '''
    # TODO
    if response is None:
        return ""

    response = response.strip()
    match = re.search(r'(select\b.*)', response, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return response

    sql_candidate = match.group(1).strip()

    fence_idx = sql_candidate.find('```')
    if fence_idx != -1:
        sql_candidate = sql_candidate[:fence_idx].strip()

    semicolon_idx = sql_candidate.find(';')
    if semicolon_idx != -1:
        sql_candidate = sql_candidate[:semicolon_idx]

    return sql_candidate.strip()

def save_logs(output_path, sql_em, record_em, record_f1, error_msgs):
    '''
    Save the logs of the experiment to files.
    You can change the format as needed.
    '''
    with open(output_path, "w") as f:
        f.write(f"SQL EM: {sql_em}\nRecord EM: {record_em}\nRecord F1: {record_f1}\nModel Error Messages: {error_msgs}\n")
