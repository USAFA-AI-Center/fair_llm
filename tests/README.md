# Testing Documentation

This directory contains comprehensive unit tests for the fair_llm project.

## Test Structure

The test structure mirrors the main project structure:

```
tests/
├── modules/
│   ├── action/
│   │   └── tools/
│   │       └── test_registry.py
│   ├── agent/
│   ├── communication/
│   ├── learning/
│   ├── mal/
│   ├── memory/
│   ├── perception/
│   ├── planning/
│   └── security/
└── core/
```

## Running Tests

### Using the Test Runner Script

The easiest way to run tests is using the provided test runner script:

```bash
# Run all tests
python run_tests.py

# Run all tests in verbose mode
python run_tests.py -v

# Run specific test file
python run_tests.py tests/modules/action/tools/test_registry.py

# Run specific test file in verbose mode
python run_tests.py tests/modules/action/tools/test_registry.py -v

# Run tests with coverage reporting
python run_tests.py --coverage
```

### Using pytest directly

You can also run tests directly with pytest:

```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/modules/action/tools/test_registry.py

# Run tests in verbose mode
python -m pytest tests/ -v

# Run tests with coverage
python -m pytest tests/ --cov=modules --cov=core --cov-report=term-missing
```

## Test Coverage

### ToolRegistry Tests

The `test_registry.py` file provides comprehensive testing for the `ToolRegistry` class:

#### Core Functionality Tests
- ✅ Tool registration and retrieval
- ✅ Error handling for invalid tools
- ✅ Tool overwriting behavior
- ✅ Multiple tool registration

#### Utility Method Tests
- ✅ Tool removal and clearing
- ✅ Tool counting and emptiness checks
- ✅ Tool filtering by type
- ✅ Tool description retrieval

#### Edge Case Tests
- ✅ Very long tool names
- ✅ Unicode tool names
- ✅ Special characters in names
- ✅ Large numbers of tools
- ✅ Rapid successive operations

#### Magic Method Tests
- ✅ `__len__`, `__contains__`, `__iter__`, `__repr__`

## Writing New Tests

When adding new tests:

1. **Follow the existing structure**: Mirror the main project structure in the tests directory
2. **Use descriptive test names**: Test method names should clearly describe what they test
3. **Test both success and failure cases**: Include tests for error conditions and edge cases
4. **Use mocking appropriately**: Mock external dependencies and logging
5. **Include docstrings**: Document what each test is checking

### Example Test Structure

```python
class TestNewFeature(unittest.TestCase):
    """Test cases for the NewFeature class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.feature = NewFeature()
    
    def test_feature_success(self):
        """Test successful feature operation."""
        # Test implementation
    
    def test_feature_error_handling(self):
        """Test feature error handling."""
        # Test implementation
    
    def test_feature_edge_case(self):
        """Test feature edge case."""
        # Test implementation
```

## Test Dependencies

The tests require the following dependencies (already included in requirements.txt):
- `pytest`: Test framework
- `unittest.mock`: For mocking and patching

## Continuous Integration

Tests should be run as part of any CI/CD pipeline to ensure code quality and prevent regressions.

## Coverage Goals

Aim for at least 90% code coverage for all new code. Use the `--coverage` flag to check coverage:

```bash
python run_tests.py --coverage
```
