"""
Dataset Registry Service — Tracks source data provenance.

Every uploaded file becomes a Dataset node in Neo4j.
Provides deterministic mapping from graph evidence back to the original uploaded files.
"""
import uuid
import logging
from typing import Dict, List, Any

logger = logging.getLogger("dataset_registry")


def register_dataset(driver, case_id: str, original_filename: str, file_type: str, record_count: int) -> str:
    """Register an uploaded file as a Dataset node and return its ID."""
    dataset_id = str(uuid.uuid4())
    try:
        with driver.session() as session:
            session.run("""
                MERGE (d:Dataset {investigation_id: $cid, original_filename: $fname})
                ON CREATE SET 
                    d.dataset_id = $did,
                    d.file_type = $ftype,
                    d.record_count = $rcount,
                    d.upload_timestamp = datetime()
                ON MATCH SET
                    d.record_count = d.record_count + $rcount,
                    d.last_updated = datetime()
            """, cid=case_id, fname=original_filename, did=dataset_id, ftype=file_type, rcount=record_count)
            
            # Retrieve the dataset_id (in case it already existed)
            result = session.run("""
                MATCH (d:Dataset {investigation_id: $cid, original_filename: $fname})
                RETURN d.dataset_id AS did
            """, cid=case_id, fname=original_filename)
            record = result.single()
            if record:
                return record["did"]
    except Exception as e:
        logger.error(f"Failed to register dataset {original_filename}: {e}")
        return f"ds_{original_filename}"
    
    return dataset_id


def get_datasets(driver, case_id: str) -> List[Dict[str, Any]]:
    """Get all datasets for a case."""
    datasets = []
    try:
        with driver.session() as session:
            result = session.run("""
                MATCH (d:Dataset {investigation_id: $cid})
                RETURN d.dataset_id AS dataset_id,
                       d.original_filename AS original_filename,
                       d.file_type AS file_type,
                       d.record_count AS record_count,
                       toString(coalesce(d.upload_timestamp, d.last_updated)) AS upload_timestamp
            """, cid=case_id)
            for r in result:
                datasets.append(dict(r))
    except Exception as e:
        logger.error(f"Failed to get datasets for case {case_id}: {e}")
    return datasets
