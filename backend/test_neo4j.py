
from neo4j import GraphDatabase
driver = GraphDatabase.driver("neo4j+s://4810a292.databases.neo4j.io", auth=("4810a292", "0bWI_453SyQn4rgon233uSE28XoZQQIEbY2FudHvJG8"))
with driver.session() as session:
    res = session.run("MATCH (p:Person {case_id: 'OPERATION-BLACK'}) RETURN p.person_id AS id, p.full_name AS name LIMIT 50")
    for r in res:
        print(r)

