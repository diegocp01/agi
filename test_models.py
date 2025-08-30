#!/usr/bin/env python3
"""
Test script to debug model compatibility issues
"""

import os
import json
from openai import OpenAI

def test_model(model_name):
    """Test a specific model with a simple prompt"""
    print(f"\n=== Testing model: {model_name} ===")
    
    try:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Test 1: Simple responses API call
        print("Test 1: Responses API")
        try:
            resp = client.responses.create(
                model=model_name,
                input="Say hello in one sentence",
                max_output_tokens=50,
            )
            print(f"  Response type: {type(resp)}")
            print(f"  Response attributes: {[attr for attr in dir(resp) if not attr.startswith('_')]}")
            
            # Try to extract text
            text = extract_text(resp)
            print(f"  Extracted text: {repr(text)}")
            
        except Exception as e:
            print(f"  Error: {e}")
            print(f"  Error type: {type(e)}")
        
        # Test 2: Chat completions API call
        print("Test 2: Chat Completions API")
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": "Say hello in one sentence"}],
                max_tokens=50,
            )
            print(f"  Response type: {type(resp)}")
            print(f"  Response attributes: {[attr for attr in dir(resp) if not attr.startswith('_')]}")
            
            # Try to extract text
            text = extract_text(resp)
            print(f"  Extracted text: {repr(text)}")
            
        except Exception as e:
            print(f"  Error: {e}")
            print(f"  Error type: {type(e)}")
            
    except Exception as e:
        print(f"Failed to create client: {e}")

def extract_text(resp):
    """Extract text from various response formats"""
    # Method 1: Direct output_text attribute
    try:
        text = getattr(resp, "output_text", None)
        if text:
            return text if isinstance(text, str) else str(text)
    except Exception:
        pass
    
    # Method 2: Output content structure (for responses API)
    try:
        parts = []
        output = getattr(resp, "output", None) or []
        for out in output:
            content = getattr(out, "content", None) or []
            for c in content:
                t = getattr(c, "text", None)
                if isinstance(t, str):
                    parts.append(t)
                elif t is not None:
                    v = getattr(t, "value", None)
                    if isinstance(v, str):
                        parts.append(v)
                    else:
                        s = str(t)
                        if s and not s.startswith("<"):
                            parts.append(s)
        if parts:
            return "\n".join(parts)
    except Exception:
        pass
    
    # Method 3: Chat completions format
    try:
        choices = getattr(resp, "choices", None) or []
        if choices:
            msg = getattr(choices[0], "message", None)
            if msg is not None:
                content = getattr(msg, "content", None)
                if isinstance(content, str):
                    return content
    except Exception:
        pass
    
    # Method 4: Direct content attribute
    try:
        content = getattr(resp, "content", None)
        if isinstance(content, str):
            return content
    except Exception:
        pass
    
    return ""

if __name__ == "__main__":
    # Test different models
    models_to_test = [
        "gpt-4o-mini",
        "gpt-4o",
        "gpt-4-turbo",
        "gpt-5",
        "gpt-5o",
        "gpt-5o-mini"
    ]
    
    for model in models_to_test:
        test_model(model)
