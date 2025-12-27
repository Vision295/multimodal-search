# db_manager.py
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
import numpy as np

def connect_milvus():
    connections.connect("default", host="localhost", port="19530")

def create_databases():
    """Create both Image and Text collections, insert data, and build indexes."""
    connect_milvus()

    # Load data
    img_embeddings = np.load("data/database/img_embeddings.npy")
    txt_embeddings = np.load("data/database/txt_embeddings.npy")

    # === IMAGE COLLECTION ===
    if not utility.has_collection("Images"):
        image_id_field = FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False)
        image_vec_field = FieldSchema(name="imageVec", dtype=DataType.FLOAT_VECTOR, dim=512)
        image_schema = CollectionSchema(fields=[image_id_field, image_vec_field])
        image_col = Collection(name="Images", schema=image_schema)
        image_col.insert([list(range(len(img_embeddings))), img_embeddings])
        image_col.create_index(
            field_name="imageVec",
            index_params={"index_type": "IVF_FLAT", "metric_type": "L2", "params": {"nlist": 128}}
        )
        print("✅ Created and indexed collection: Images")
    else:
        print("ℹ️ Collection 'Images' already exists, skipping creation.")

    # === TEXT COLLECTION ===
    if not utility.has_collection("Texts"):
        text_id_field = FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False)
        text_vec_field = FieldSchema(name="textVec", dtype=DataType.FLOAT_VECTOR, dim=512)
        text_schema = CollectionSchema(fields=[text_id_field, text_vec_field])
        text_col = Collection(name="Texts", schema=text_schema)
        text_col.insert([list(range(len(txt_embeddings))), txt_embeddings])
        text_col.create_index(
            field_name="textVec",
            index_params={"index_type": "IVF_FLAT", "metric_type": "L2", "params": {"nlist": 128}}
        )
        print("✅ Created and indexed collection: Texts")
    else:
        print("ℹ️ Collection 'Texts' already exists, skipping creation.")

def delete_databases():
    """Delete both collections from Milvus."""
    connect_milvus()

    if utility.has_collection("Images"):
        utility.drop_collection("Images")
        print("🗑️ Deleted collection: Images")

    if utility.has_collection("Texts"):
        utility.drop_collection("Texts")
        print("🗑️ Deleted collection: Texts")

    print("✅ All specified collections deleted.")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Manage Milvus databases")
    parser.add_argument("action", choices=["create", "delete"], help="Create or delete the databases")
    args = parser.parse_args()

    if args.action == "create":
        create_databases()
    elif args.action == "delete":
        delete_databases()
