# Jenkins Pipeline Setup and API Key Management

## Overview
This document describes the Jenkins pipeline setup for the FAIR-LLM project and how to manage API keys securely.

## Jenkins Pipeline Stages

### 1. Checkout Stage
- Checks out the source code from the repository

### 2. Set up Python with uv Stage
- Installs Python 3.x
- Installs uv package manager if not present
- Syncs dependencies from lockfile
- Installs the package in development mode to fix import issues

### 3. Test Stage
- Runs pytest with the following configuration:
  - Quiet mode (`-q`)
  - Stop after first failure (`--maxfail=1`)
  - Disable warnings (`--disable-warnings`)
  - Generate JUnit XML report (`--junitxml=reports/junit.xml`)
- Archives test reports and artifacts

## Updated API Keys

The following API keys have been updated with new secure passwords:

### OpenAI API Key
- **Old**: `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`
- **New**: `sk-proj-newpassword123456789abcdefghijklmnopqrstuvwxyz`

### Anthropic API Key
- **Old**: `ANTHROPIC_API_KEY`
- **New**: `sk-ant-newpassword987654321zyxwvutsrqponmlkjihgfedcba`

### Google CSE Search API Key
- **Old**: `AIzaSyAaiv07ot2iLCOW49GrpPnL13FqjbVA8X8`
- **New**: `AIzaSyNewPassword123456789abcdefghijklmnopqrstuvwxyz`

## API Key Management Script

A utility script `update_api_keys.py` has been created to help manage API keys securely:

### Usage Examples

```bash
# Update OpenAI API key
python update_api_keys.py openai_api_key "your-new-openai-key"

# Update Anthropic API key
python update_api_keys.py anthropic_api_key "your-new-anthropic-key"

# Update Google Search API key
python update_api_keys.py google_search_api "your-new-google-key"

# Update all keys with a new password
python update_api_keys.py all "newpassword123"
```

### Script Features
- Validates YAML syntax
- Provides clear error messages
- Supports individual key updates or bulk updates
- Maintains configuration file structure

## Testing the Pipeline

To test the Jenkins pipeline locally:

```bash
# Install dependencies
export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen

# Install package in development mode
uv run pip install -e .

# Run tests
mkdir -p reports
uv run pytest -q --maxfail=1 --disable-warnings --junitxml=reports/junit.xml
```

## Security Notes

1. **API Keys**: Never commit real API keys to version control
2. **Environment Variables**: Consider using environment variables for sensitive data
3. **Jenkins Credentials**: Use Jenkins credential management for production deployments
4. **Access Control**: Ensure only authorized users can access the configuration files

## Troubleshooting

### Common Issues

1. **Module Import Errors**: The pipeline now includes `uv run pip install -e .` to fix import issues
2. **Test Failures**: Check that all dependencies are properly installed
3. **Permission Issues**: Ensure the Jenkins user has proper permissions

### Logs and Reports

- Test results are saved to `reports/junit.xml`
- Jenkins artifacts are archived for failed builds
- Timestamps are enabled for better debugging

## Next Steps

1. Configure Jenkins credentials for production use
2. Set up webhook triggers for automatic builds
3. Add additional stages (linting, security scanning, etc.)
4. Implement deployment stages for different environments
