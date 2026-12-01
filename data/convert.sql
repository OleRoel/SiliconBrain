-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
COPY (
    SELECT
        label,
        list_transform(
            string_split(pixels, ',')::INTEGER[],
            lambda x : (x::FLOAT / 252.45) + 0.01
        ) AS pixels
    FROM read_csv('${input}',
        delim = '|',
        header = true,
        columns = {
            'label': 'INT',
            'pixels': 'VARCHAR'
        })
) TO '${output}';
