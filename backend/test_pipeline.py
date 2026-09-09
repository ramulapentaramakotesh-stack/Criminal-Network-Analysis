import httpx
import json
import logging

logging.basicConfig(level=logging.INFO)

def run_test():
    url = "http://localhost:8000/chat"
    payload = {
        "query": "Who is Farhan Qureshi and who did he communicate with?",
        "case_id": "OPERATION--RED",
        "user_id": "test_user@example.com"
    }

    try:
        response = httpx.post(url, json=payload, timeout=30.0)
        response.raise_for_status()
        
        data = response.json()
        
        # We expect data to be the direct serialization of InvestigationResult
        assert "answer" in data, "Missing 'answer' field"
        assert "source_reports" in data, "Missing 'source_reports' field"
        assert "entity_flow" in data, "Missing 'entity_flow' field"
        assert "nodes" in data["entity_flow"], "Missing 'nodes' in entity_flow"
        assert "edges" in data["entity_flow"], "Missing 'edges' in entity_flow"
        
        logging.info("End-to-End Test Passed!")
        logging.info(f"Answer: {data.get('answer', '')}")
        logging.info(f"Number of source reports: {len(data.get('source_reports', []))}")
        logging.info(f"Graph nodes: {len(data.get('entity_flow', {}).get('nodes', []))}")
        logging.info(f"Graph edges: {len(data.get('entity_flow', {}).get('edges', []))}")

    except Exception as e:
        logging.error(f"End-to-End Test Failed: {e}")

if __name__ == "__main__":
    run_test()
