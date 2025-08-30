# Model Compatibility Fix

## Problem
The webapp was failing with newer models like GPT-5, showing the error:
```
[error] No usable text returned by the model.
```

## Root Cause
The issue was in the `extract_output_text` function which wasn't properly handling different response formats from various OpenAI models. Some models return responses in different structures, and the function wasn't robust enough to extract text from all formats.

## Fixes Applied

### 1. Enhanced `extract_output_text` Function
- Added multiple fallback methods to extract text from different response formats
- Added support for direct content attributes
- Added string conversion fallback for edge cases
- Added debug logging to help identify response structures

### 2. API Fallback Mechanism
- Added automatic fallback from Responses API to Chat Completions API
- Some models may not support the Responses API format
- The system now tries Responses API first, then falls back to Chat Completions

### 3. Improved Error Handling
- Better model validation that tests actual API calls
- More specific error messages for different failure types
- Graceful handling of unsupported models

### 4. Enhanced Logging
- Added logging to track session starts/stops
- Added debug logging for empty responses
- Added warning logs for failed operations

### 5. Test Endpoint
- Added `/test-model` endpoint to debug model compatibility
- Tests both Responses API and Chat Completions API
- Returns detailed information about response structures

## Testing

### Test Individual Models
You can test specific models using the test endpoint:

```bash
curl -X POST http://localhost:5001/test-model \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-5"}'
```

### Test Script
Run the test script to check multiple models:

```bash
python test_models.py
```

### Manual Testing
1. Start the webapp: `python webapp/app.py`
2. Open http://localhost:5001
3. Try different models in the UI
4. Check the console logs for debugging information

## Supported Models
The fix should now work with:
- gpt-4o-mini (original working model)
- gpt-4o
- gpt-4-turbo
- gpt-5
- gpt-5o
- gpt-5o-mini
- And other OpenAI models

## Debugging
If you still encounter issues:

1. Check the console logs for detailed error messages
2. Use the `/test-model` endpoint to verify model compatibility
3. Look for "Switching to chat completions API" messages in logs
4. Check if the model is available in your OpenAI account

## Files Modified
- `webapp/app.py` - Main application with all fixes
- `test_models.py` - Test script for debugging
- `MODEL_COMPATIBILITY_FIX.md` - This documentation
