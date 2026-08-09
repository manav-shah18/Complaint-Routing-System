import json
import sys
import os

sys.stdout.reconfigure(encoding='utf-8')

# Ensure the parent directory is in the path so we can import 'nlp' as a package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from nlp.pipeline import NLPPipeline

def main():
    pipeline = NLPPipeline()
    
    test_examples = [
        ("Normal complaint", "I tried to call your customer service but nobody picked up. I want a refund."),
        ("Complaint containing emojis", "My package is completely broken! 😡😭 Fix this now."),
        ("Complaint containing contractions", "I didn't receive my order and I can't find the tracking number."),
        ("Complaint containing negation", "I will never buy from you again. This is not what I ordered."),
        ("Complaint containing money", "You charged me $45.99 instead of $30.00."),
        ("Complaint containing dates", "I placed the order on 12/05/2023 and it is still missing."),
        ("Complaint containing an order ID", "My order ID: 987654321 is delayed."),
        ("Complaint containing URLs", "I found a better deal at http://example.com."),
        ("Empty/invalid input", ""),
        ("Complaint with unusual punctuation", "Help!!! ??? *** My account is locked.....")
    ]
    
    print("==================================================")
    print("Running NLP Pipeline Tests")
    print("==================================================")
    
    for i, (desc, text) in enumerate(test_examples, 1):
        print(f"\nTest {i}: {desc}")
        print(f"Input: {text!r}")
        
        result = pipeline.process(text)
        
        if result["status"] == "error":
            print(f"Result Status: ERROR - {result['validation_message']}")
        else:
            print("Result Status: SUCCESS")
            # Pretty print a subset of interesting fields to keep output manageable
            prep = result.get("preprocessing", {})
            print(f"  Normalized:  {prep.get('normalized')}")
            print(f"  Cleaned:     {prep.get('cleaned')}")
            print(f"  Tokens:      {prep.get('tokens')}")
            print(f"  Lemmatized:  {prep.get('lemmatized')}")
            print(f"  Extracted:   {json.dumps(result.get('extraction', {}).get('structured_info', {}))}")
            
if __name__ == "__main__":
    main()
