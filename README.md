All files are located in a directory :
.
├── app.py
├── data
│   ├── database
│   └── query
├── db_manager.py
├── example
│   ├── milvus
│   ├── milvus_diskann_example.py
│   ├── README.md
│   └── start.sh
├── homework3
│   └── example
├── milvus
├── practice 3.pdf
├── README.md
├── retriever.py


49005730.zip contains : app.py, db_manager.py, retriever.py and README.md
TO RUN :
      - sudo docker start milvus-standalone
      - python db_manager.py create
      - python app.py