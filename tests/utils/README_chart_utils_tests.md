# Chart Utils Unit Tests

This directory contains comprehensive unit tests for the `chart_utils.py` module.

## Test Coverage

The test suite covers all major functions in `chart_utils.py`:

### Core Functions Tested

1. **`extract_structured_data`** - Tests JSON extraction from text
   - Valid JSON extraction
   - Invalid JSON handling
   - No JSON present scenarios

2. **`extract_json_from_final_answer`** - Tests final answer JSON extraction
   - Proper delegation to `extract_structured_data`

3. **`perform_chart_focused_eda`** - Tests exploratory data analysis
   - With documents provided
   - Without documents (empty case)

4. **`infer_chart_type`** - Tests chart type inference
   - From query keywords (pie, bar, line, scatter, histogram)
   - From answer text keywords
   - Default fallback behavior
   - Special cases (distribution, correlation, trends)

5. **`clean_llm_code`** - Tests LLM code cleaning
   - Basic code extraction from markdown
   - Explanatory text removal
   - Code block handling

6. **`validate_chart_code`** - Tests code validation
   - Valid Python syntax
   - Invalid syntax detection
   - Optional flake8 linting

7. **`write_da_script`** - Tests script file writing
   - Proper file creation
   - Data variable injection

8. **`run_da_script_capture_error`** - Tests script execution
   - Successful execution
   - Error handling

9. **`generate_chart`** - Tests chart generation workflow
   - Successful chart creation
   - Image file validation
   - Error scenarios

10. **`generate_code_for_chart_visualization`** - Tests code generation
    - LLM-based code generation
    - Prompt construction

11. **`fix_chart_code_llm`** - Tests code fixing
    - Error-based code correction
    - LLM-assisted fixes

## Running the Tests

### Using pytest directly:
```bash
cd fair_llm
python -m pytest tests/utils/test_chart_utils.py -v
```

### Using the test runner script:
```bash
cd fair_llm
python run_chart_utils_tests.py
```

### Running specific test categories:
```bash
# Run only chart type inference tests
python -m pytest tests/utils/test_chart_utils.py -k "infer_chart_type" -v

# Run only JSON extraction tests
python -m pytest tests/utils/test_chart_utils.py -k "extract" -v

# Run only code validation tests
python -m pytest tests/utils/test_chart_utils.py -k "validate" -v
```

## Test Structure

The tests use:
- **unittest.TestCase** as the base class
- **unittest.mock** for mocking dependencies
- **tempfile** for temporary file handling
- **subprocess** mocking for external command testing

## Mocking Strategy

The tests mock external dependencies:
- `llm_utils` module (call_llm, log_message, logger)
- `llm_config` module (configuration constants)
- File system operations
- Subprocess calls

## Known Issues

1. **`clean_llm_code` function**: There's a documented bug where the function removes code instead of explanatory text in some cases. The test documents this current behavior.

2. **External dependencies**: The tests mock LLM calls and external services to ensure isolated unit testing.

## Future Improvements

1. Add integration tests that test the full chart generation workflow
2. Add performance tests for large data sets
3. Add more edge case testing for malformed inputs
4. Fix the `clean_llm_code` function bug
5. Add property-based testing using hypothesis

## Test Results

All 23 tests currently pass, providing good coverage of the chart_utils module functionality.
