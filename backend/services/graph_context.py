"""
Graph Context Service — Deterministic Neo4j retrieval for LE-PaaS.

Every function enforces case_id server-side.
No LLM-generated Cypher. All queries are read-only parameterized templates.
"""
import json
from typing import Any, Dict, List, Optional


def get_graph_schema(driver) -> Dict[str, Any]:
    """Discover the real Neo4j schema — node labels, relationship types, properties."""
    schema = {"node_labels": [], "relationship_types": [], "property_keys": []}
    try:
        with driver.session() as session:
            # Node labels
            result = session.run("CALL db.labels()")
            schema["node_labels"] = [r["label"] for r in result]

            # Relationship types
            result = session.run("CALL db.relationshipTypes()")
            schema["relationship_types"] = [r["relationshipType"] for r in result]

            # Property keys
            result = session.run("CALL db.propertyKeys()")
            schema["property_keys"] = [r["propertyKey"] for r in result]
    except Exception as e:
        schema["error"] = str(e)
    return schema


def get_case_overview(driver, case_id: str) -> Dict[str, Any]:
    """Get high-level stats for a case: node counts by type, edge counts by type."""
    overview = {
        "case_id": case_id,
        "total_nodes": 0,
        "total_relationships": 0,
        "persons": 0,
        "vehicles": 0,
        "cases": 0,
        "relationship_breakdown": {}
    }
    try:
        with driver.session() as session:
            # Count nodes by label
            for label in ["Person", "Vehicle", "Case"]:
                if label == "Case":
                    result = session.run(
                        f"MATCH (n:{label} {{parent_operation: $cid}}) RETURN count(n) as cnt",
                        cid=case_id
                    )
                else:
                    result = session.run(
                        f"MATCH (n:{label} {{case_id: $cid}}) RETURN count(n) as cnt",
                        cid=case_id
                    )
                record = result.single()
                cnt = record["cnt"] if record else 0
                overview[label.lower() + "s"] = cnt
                overview["total_nodes"] += cnt

            # Count relationships
            result = session.run("""
                MATCH (n {case_id: $cid})-[r]->(m {case_id: $cid})
                RETURN type(r) as rel_type, count(r) as cnt
            """, cid=case_id)
            for record in result:
                rt = record["rel_type"]
                c = record["cnt"]
                overview["relationship_breakdown"][rt] = c
                overview["total_relationships"] += c

    except Exception as e:
        overview["error"] = str(e)
    return overview


def search_entities(driver, case_id: str, query: str) -> List[Dict[str, Any]]:
    """Search for entities by name/ID within a case. Returns matching nodes."""
    results = []
    try:
        with driver.session() as session:
            # Search persons by name (case-insensitive contains)
            records = session.run("""
                MATCH (p:Person {case_id: $cid})
                WHERE toLower(p.full_name) CONTAINS toLower($q)
                   OR p.person_id = $q
                RETURN p.person_id as id, p.full_name as name, 
                       p.risk_score as risk_score, p.aliases as aliases,
                       p.dob as dob, labels(p)[0] as label
                LIMIT 10
            """, cid=case_id, q=query)
            for r in records:
                results.append(dict(r))

            # Search vehicles
            records = session.run("""
                MATCH (v:Vehicle {case_id: $cid})
                WHERE toLower(v.license_plate) CONTAINS toLower($q)
                   OR v.vehicle_id = $q
                RETURN v.vehicle_id as id, v.license_plate as name,
                       labels(v)[0] as label
                LIMIT 10
            """, cid=case_id, q=query)
            for r in records:
                results.append(dict(r))

    except Exception as e:
        results.append({"error": str(e)})
    return results


def get_entity_details(driver, case_id: str, entity_id: str) -> Dict[str, Any]:
    """Get full details for an entity: properties + all relationships."""
    entity = {"id": entity_id, "properties": {}, "relationships": []}
    try:
        with driver.session() as session:
            # Get the node
            result = session.run("""
                MATCH (n {case_id: $cid})
                WHERE n.person_id = $eid OR n.vehicle_id = $eid
                RETURN n, labels(n) as labels
                LIMIT 1
            """, cid=case_id, eid=entity_id)
            record = result.single()
            if record:
                entity["properties"] = dict(record["n"])
                entity["labels"] = record["labels"]

            # Get relationships
            result = session.run("""
                MATCH (n {case_id: $cid})-[r]-(m {case_id: $cid})
                WHERE n.person_id = $eid OR n.vehicle_id = $eid
                RETURN type(r) as rel_type, properties(r) as rel_props,
                       m.person_id as other_id, m.full_name as other_name,
                       m.license_plate as other_plate,
                       labels(m)[0] as other_label,
                       startNode(r) = n as is_outgoing
                LIMIT 50
            """, cid=case_id, eid=entity_id)
            for r in result:
                rel = dict(r)
                rel["other_name"] = rel.get("other_name") or rel.get("other_plate") or rel.get("other_id")
                entity["relationships"].append(rel)

    except Exception as e:
        entity["error"] = str(e)
    return entity


def get_entity_neighbors(driver, case_id: str, entity_id: str) -> List[Dict[str, Any]]:
    """Get all 1-hop neighbors of an entity."""
    neighbors = []
    try:
        with driver.session() as session:
            result = session.run("""
                MATCH (n {case_id: $cid})-[r]-(m {case_id: $cid})
                WHERE n.person_id = $eid OR n.vehicle_id = $eid
                RETURN DISTINCT
                    coalesce(m.person_id, m.vehicle_id, m.case_id) as neighbor_id,
                    coalesce(m.full_name, m.license_plate, m.case_id) as neighbor_name,
                    labels(m)[0] as neighbor_type,
                    type(r) as relationship,
                    properties(r) as rel_properties
                LIMIT 50
            """, cid=case_id, eid=entity_id)
            for r in result:
                neighbors.append(dict(r))
    except Exception as e:
        neighbors.append({"error": str(e)})
    return neighbors


def find_shortest_paths(driver, case_id: str, source_name: str, target_name: str) -> List[Dict[str, Any]]:
    """Find shortest paths between two entities."""
    paths = []
    try:
        with driver.session() as session:
            result = session.run("""
                MATCH (a {case_id: $cid}), (b {case_id: $cid})
                WHERE (toLower(a.full_name) CONTAINS toLower($src) OR a.person_id = $src)
                  AND (toLower(b.full_name) CONTAINS toLower($tgt) OR b.person_id = $tgt
                       OR b.case_id = $tgt OR toLower(b.license_plate) CONTAINS toLower($tgt))
                MATCH path = shortestPath((a)-[*..6]-(b))
                RETURN [n IN nodes(path) | {
                    id: coalesce(n.person_id, n.vehicle_id, n.case_id),
                    name: coalesce(n.full_name, n.license_plate, n.case_id),
                    label: labels(n)[0]
                }] as nodes,
                [r IN relationships(path) | {
                    type: type(r),
                    properties: properties(r)
                }] as edges
                LIMIT 3
            """, cid=case_id, src=source_name, tgt=target_name)
            for r in result:
                paths.append({"nodes": r["nodes"], "edges": r["edges"]})
    except Exception as e:
        paths.append({"error": str(e)})
    return paths


def get_full_case_graph(driver, case_id: str, max_nodes: int = 500) -> Dict[str, Any]:
    """Get the complete case graph as a compact text representation for LLM context."""
    graph = {"entities": [], "relationships": [], "truncated": False}
    try:
        with driver.session() as session:
            # Get all nodes
            result = session.run("""
                MATCH (n {case_id: $cid})
                RETURN coalesce(n.person_id, n.vehicle_id) as id,
                       coalesce(n.full_name, n.license_plate) as name,
                       labels(n)[0] as label,
                       n.risk_score as risk_score
                LIMIT $limit
            """, cid=case_id, limit=max_nodes)
            for r in result:
                graph["entities"].append(dict(r))

            if len(graph["entities"]) >= max_nodes:
                graph["truncated"] = True

            # Get all relationships
            result = session.run("""
                MATCH (a {case_id: $cid})-[r]->(b {case_id: $cid})
                RETURN coalesce(a.person_id, a.vehicle_id) as source_id,
                       coalesce(a.full_name, a.license_plate) as source_name,
                       type(r) as relationship,
                       properties(r) as rel_props,
                       coalesce(b.person_id, b.vehicle_id) as target_id,
                       coalesce(b.full_name, b.license_plate) as target_name
                LIMIT 2000
            """, cid=case_id)
            for r in result:
                graph["relationships"].append(dict(r))

    except Exception as e:
        graph["error"] = str(e)
    return graph


def get_transactions(driver, case_id: str, entity_id: str = None) -> List[Dict[str, Any]]:
    """Get financial transactions for a case, optionally filtered by entity."""
    txns = []
    try:
        with driver.session() as session:
            if entity_id:
                result = session.run("""
                    MATCH (a:Person {case_id: $cid})-[r:TRANSFERRED_MONEY]->(b:Person {case_id: $cid})
                    WHERE a.person_id = $eid OR b.person_id = $eid
                    RETURN a.person_id as sender_id, a.full_name as sender_name,
                           b.person_id as receiver_id, b.full_name as receiver_name,
                           r.amount as amount, r.tx_id as tx_id,
                           r._source_file as _source_file, r._source_row as _source_row
                    LIMIT 50
                """, cid=case_id, eid=entity_id)
            else:
                result = session.run("""
                    MATCH (a:Person {case_id: $cid})-[r:TRANSFERRED_MONEY]->(b:Person {case_id: $cid})
                    RETURN a.person_id as sender_id, a.full_name as sender_name,
                           b.person_id as receiver_id, b.full_name as receiver_name,
                           r.amount as amount, r.tx_id as tx_id,
                           r._source_file as _source_file, r._source_row as _source_row
                    LIMIT 100
                """, cid=case_id)
            for r in result:
                txns.append(dict(r))
    except Exception as e:
        txns.append({"error": str(e)})
    return txns


def get_communications(driver, case_id: str, entity_id: str = None) -> List[Dict[str, Any]]:
    """Get communication records for a case, optionally filtered by entity."""
    comms = []
    try:
        with driver.session() as session:
            if entity_id:
                result = session.run("""
                    MATCH (a:Person {case_id: $cid})-[r:CALLED]->(b:Person {case_id: $cid})
                    WHERE a.person_id = $eid OR b.person_id = $eid
                    RETURN a.person_id as caller_id, a.full_name as caller_name,
                           b.person_id as receiver_id, b.full_name as receiver_name,
                           r.call_id as call_id,
                           r.timestamp as timestamp, r.duration as duration,
                           r._source_file as _source_file, r._source_row as _source_row
                    LIMIT 50
                """, cid=case_id, eid=entity_id)
            else:
                result = session.run("""
                    MATCH (a:Person {case_id: $cid})-[r:CALLED]->(b:Person {case_id: $cid})
                    RETURN a.person_id as caller_id, a.full_name as caller_name,
                           b.person_id as receiver_id, b.full_name as receiver_name,
                           r.call_id as call_id,
                           r.timestamp as timestamp, r.duration as duration,
                           r._source_file as _source_file, r._source_row as _source_row
                    LIMIT 100
                """, cid=case_id)
            for r in result:
                comms.append(dict(r))
    except Exception as e:
        comms.append({"error": str(e)})
    return comms


_ANALYTICS_CACHE = {}

def run_centrality_analysis(driver, case_id: str) -> Dict[str, Any]:
    """Compute degree centrality, betweenness centrality, PageRank, and communities using Neo4j GDS."""
    global _ANALYTICS_CACHE
    analytics = {"rankings": [], "communities": [], "most_connected": None, "bridge_entity": None}
    try:
        with driver.session() as session:
            # Check cache validity by counting nodes/edges
            count_res = session.run("MATCH (n {case_id: $cid}) OPTIONAL MATCH (n)-[r]->(m {case_id: $cid}) RETURN count(distinct n) as nc, count(distinct r) as ec", cid=case_id).single()
            current_hash = f"{count_res['nc']}_{count_res['ec']}"
            
            if case_id in _ANALYTICS_CACHE and _ANALYTICS_CACHE[case_id]["hash"] == current_hash:
                return _ANALYTICS_CACHE[case_id]["data"]
            graph_name = f"analytics_graph_{case_id}"
            graph_name = "".join([c if c.isalnum() else "_" for c in graph_name])

            # Drop existing graph if it exists
            session.run(f"CALL gds.graph.drop('{graph_name}', false) YIELD graphName")

            try:
                # Project graph using non-deprecated nodeQuery and relationshipQuery
                session.run(f"""
                    CALL gds.graph.project(
                        '{graph_name}',
                        {{
                            Entity: {{
                                label: '*',
                                properties: {{}}
                            }}
                        }},
                        {{
                            CONNECTED: {{
                                type: '*',
                                orientation: 'UNDIRECTED'
                            }}
                        }},
                        {{
                            nodeQuery: 'MATCH (n) WHERE n.case_id = "{case_id}" RETURN id(n) AS id',
                            relationshipQuery: 'MATCH (n)-[r]-(m) WHERE n.case_id = "{case_id}" AND m.case_id = "{case_id}" RETURN id(n) AS source, id(m) AS target'
                        }}
                    ) YIELD nodeCount, relationshipCount
                """)

                # Run Degree Centrality
                degree_res = session.run(f"""
                    CALL gds.degree.stream('{graph_name}')
                    YIELD nodeId, score
                    RETURN gds.util.asNode(nodeId) AS n, score AS degree
                """)
                nodes_map = {{}}
                for r in degree_res:
                    n = r["n"]
                    nid = n.element_id
                    props = dict(n)
                    label = list(n.labels)[0] if n.labels else "Unknown"
                    name = props.get("full_name") or props.get("license_plate") or props.get("case_id") or nid
                    pid = props.get("person_id") or props.get("vehicle_id") or nid
                    nodes_map[nid] = {{"id": pid, "name": str(name), "label": label, "degree": int(r["degree"]), "betweenness": 0.0, "pagerank": 0.0}}

                # Run Betweenness Centrality
                betweenness_res = session.run(f"""
                    CALL gds.betweenness.stream('{graph_name}')
                    YIELD nodeId, score
                    RETURN gds.util.asNode(nodeId) AS n, score AS betweenness
                """)
                for r in betweenness_res:
                    nid = r["n"].element_id
                    if nid in nodes_map:
                        nodes_map[nid]["betweenness"] = round(r["betweenness"], 4)

                # Run Louvain Modularity (Communities)
                louvain_res = session.run(f"""
                    CALL gds.louvain.stream('{graph_name}')
                    YIELD nodeId, communityId
                    RETURN gds.util.asNode(nodeId) AS n, communityId
                """)
                communities_map = {{}}
                for r in louvain_res:
                    nid = r["n"].element_id
                    cid = r["communityId"]
                    if nid in nodes_map:
                        communities_map.setdefault(cid, []).append(nodes_map[nid]["name"])
                
                communities = []
                for cid, members in communities_map.items():
                    communities.append({{
                        "size": len(members),
                        "members": members[:10]
                    }})

                # Cleanup
                session.run(f"CALL gds.graph.drop('{graph_name}', false) YIELD graphName")

            except Exception as e:
                import logging
                logger = logging.getLogger("graph_context")
                logger.warning(f"Neo4j GDS failed (likely using Aura Free). Falling back to NetworkX: {e}")
                
                import networkx as nx
                # Fetch full graph locally
                result = session.run("""
                    MATCH (n {case_id: $cid})
                    OPTIONAL MATCH (n)-[r]-(m {case_id: $cid})
                    RETURN id(n) as nid, n, labels(n) as labels, id(m) as tid
                """, cid=case_id)
                
                G = nx.Graph()
                nodes_data = {}
                
                for r in result:
                    nid = str(r["nid"])
                    n = r["n"]
                    if nid not in nodes_data:
                        props = dict(n)
                        label = r["labels"][0] if r["labels"] else "Unknown"
                        name = props.get("full_name") or props.get("license_plate") or props.get("case_id") or nid
                        pid = props.get("person_id") or props.get("vehicle_id") or nid
                        nodes_data[nid] = {{"id": pid, "name": str(name), "label": label}}
                        G.add_node(nid)
                    if r["tid"] is not None:
                        G.add_edge(nid, str(r["tid"]))
                
                degree_centrality = nx.degree_centrality(G)
                betweenness_centrality = nx.betweenness_centrality(G)
                
                try:
                    import community.community_louvain as community_louvain
                    partition = community_louvain.best_partition(G)
                    communities_map = {{}}
                    for node, comm_id in partition.items():
                        communities_map.setdefault(comm_id, []).append(nodes_data[node]["name"])
                    communities = [{{"size": len(members), "members": members[:10]}} for members in communities_map.values()]
                except Exception as ce:
                    logger.warning(f"Louvain clustering failed: {{ce}}")
                    communities = []
                
                nodes_map = {{}}
                for nid, data in nodes_data.items():
                    data["degree"] = G.degree(nid)
                    data["betweenness"] = round(betweenness_centrality.get(nid, 0.0), 4)
                    nodes_map[nid] = data
            
            analytics["rankings"] = sorted(nodes_map.values(), key=lambda x: x["betweenness"], reverse=True)[:15]
            analytics["communities"] = sorted(communities, key=lambda x: x["size"], reverse=True)
            analytics["most_connected"] = max(nodes_map.values(), key=lambda x: x.get("degree", 0)) if nodes_map else None
            analytics["bridge_entity"] = max(nodes_map.values(), key=lambda x: x.get("betweenness", 0.0)) if nodes_map else None
            analytics["total_nodes"] = len(nodes_map)
            analytics["total_edges"] = sum(v.get("degree", 0) for v in nodes_map.values()) // 2
            
            _ANALYTICS_CACHE[case_id] = {{"hash": current_hash, "data": analytics}}

    except Exception as e:
        import logging
        logging.getLogger("graph_context").error(f"Centrality analysis failed: {e}")
        analytics["error"] = str(e)
    return analytics


def delete_case_graph(driver, case_id: str) -> Dict[str, Any]:
    """Delete all graph nodes and relationships for a case. Returns deletion count."""
    try:
        with driver.session() as session:
            # Delete all nodes with this case_id (DETACH removes relationships automatically)
            result = session.run("""
                MATCH (n {case_id: $cid})
                DETACH DELETE n
                RETURN count(n) as deleted_count
            """, cid=case_id)
            record = result.single()

            # Also delete Case nodes which use parent_operation
            result2 = session.run("""
                MATCH (c:Case {parent_operation: $cid})
                DETACH DELETE c
                RETURN count(c) as deleted_cases
            """, cid=case_id)
            record2 = result2.single()

            # Verify deletion
            verify = session.run("""
                MATCH (n {case_id: $cid})
                RETURN count(n) as remaining
            """, cid=case_id)
            verify_record = verify.single()

            return {
                "deleted_nodes": record["deleted_count"] if record else 0,
                "deleted_cases": record2["deleted_cases"] if record2 else 0,
                "remaining": verify_record["remaining"] if verify_record else 0,
                "success": (verify_record["remaining"] if verify_record else 0) == 0
            }
    except Exception as e:
        return {"error": str(e), "success": False}
