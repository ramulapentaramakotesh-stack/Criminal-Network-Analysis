import logging
from typing import Dict, Any, List

from services.investigation_ai import get_llm_client

logger = logging.getLogger(__name__)

def generate_network_analytics_report(case_id: str, graph_stats: Dict[str, Any], chat_history: List[Dict[str, str]] = None) -> str:
    """Uses the LLM to generate a comprehensive intelligence report based on raw graph metrics and chat history."""
    client, model = get_llm_client()
    if not client:
        return "AI Engine is offline. Cannot generate intelligence report."

    # Extract key stats to summarize
    communities = graph_stats.get("communities", [])
    rankings = graph_stats.get("rankings", [])
    bridge_entity = graph_stats.get("bridge_entity", {})
    most_connected = graph_stats.get("most_connected", {})
    
    # Format chat history context
    history_context = "No chat history available."
    if chat_history and len(chat_history) > 0:
        history_lines = []
        for msg in chat_history:
            role = "Officer" if msg.get("role") == "user" else "AI"
            content = msg.get("content", "").replace('\n', ' ')
            history_lines.append(f"{role}: {content}")
        history_context = "\n".join(history_lines)

    prompt = f"""You are a senior intelligence analyst reviewing the network topography for Case: {case_id}.
I have run graph data science algorithms (Degree Centrality, Betweenness Centrality, Louvain Community Detection) on the case evidence. 
I am also providing you with the chat history between the investigating officer and the AI to give you context on what was investigated.

## 1. Officer's Investigation Path (Chat History)
{history_context}

## 2. Raw Graph Metrics
1. Most Connected Entity (Highest Degree Centrality - direct influence): 
   {most_connected.get('name')} ({most_connected.get('label')}) - {most_connected.get('degree')} connections.
   
2. Critical Bridge Entity (Highest Betweenness Centrality - controls flow between groups):
   {bridge_entity.get('name')} ({bridge_entity.get('label')}) - Betweenness Score: {bridge_entity.get('betweenness')}

3. Top 5 Entities by Centrality (Key targets):
   {chr(10).join([f"- {r.get('name')} ({r.get('label')}): Degree={r.get('degree')}, Betweenness={r.get('betweenness')}" for r in rankings[:5]])}

4. Network Communities (Syndicates/Sub-groups detected by Louvain):
   {chr(10).join([f"- Cluster {i+1} ({c.get('size')} entities): Includes {', '.join(c.get('members', [])[:5])}" for i, c in enumerate(communities)])}

TASK:
Write a comprehensive, highly-detailed "Network Intelligence Report" formatted nicely in Markdown.
The report MUST include the following 4 sections:

### 1. Investigation Context
Based on the chat history, summarize what the officer was looking for, their main targets, and the trajectory of their investigation.

### 2. Network Topography
Explain how the overall dataset is networked together. Do NOT just repeat numbers. Interpret what this mathematical structure means in the real world. 

### 3. Key Players & Syndicates
Identify the power dynamics based on the graph metrics. Who is the likely kingpin/hub? Who is the broker/facilitator connecting isolated groups? What do the distinct communities suggest about their operations (e.g., separate cells, isolated financial arms)?

### 4. Tactical Script
Recommend tactical next steps based on structural vulnerabilities (e.g., removing the bridge entity to splinter the network, following financial trails). Provide a detailed script for the officer.

Maintain a formal, analytical law-enforcement tone. Output ONLY the markdown report.
"""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a senior intelligence analyst for a law enforcement agency."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=2500
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"Failed to generate analytics report: {e}")
        return f"Error generating report: {e}"

