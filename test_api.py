"""
Test script for the RAG API
"""
import requests
import json

BASE_URL = "http://localhost:8000"

def test_search():
    """Test the search endpoint with a sample clinical note"""
    
    # Sample clinical note
    clinical_note = """
    Patient presents with acute chest pain and shortness of breath. 
    Symptoms started 2 hours ago. Patient has history of hypertension.
    Vital signs: BP 160/95, HR 110, RR 24, SpO2 92% on room air.
    Immediate assessment and emergency protocols initiated.
    """
    
    response = requests.post(
        f"{BASE_URL}/search",
        json={"query": clinical_note}
    )
    
    print("Search Results:")
    print(json.dumps(response.json(), indent=2))

def test_add_document():
    """Test adding a new document"""
    
    response = requests.post(
        f"{BASE_URL}/documents/add",
        params={
            "doc_link": "https://docs.example.com/cardiology",
            "title": "Cardiology Protocols",
            "description": "Comprehensive cardiac care protocols including chest pain evaluation, ECG interpretation, and cardiac emergency management."
        }
    )
    
    print("Add Document Result:")
    print(json.dumps(response.json()))

def test_get_all_documents():
    """Test retrieving all documents"""
    
    response = requests.get(f"{BASE_URL}/documents")
    
    print("All Documents:")
    print(json.dumps(response.json(), indent=2))

if __name__ == "__main__":
    print("Testing RAG API...\n")
    
    print("1. Testing search endpoint...")
    test_search()

