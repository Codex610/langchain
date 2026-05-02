from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path='document_loader/sample_data.csv')

docs = loader.load()

# print(docs)
# print(len(docs))
print(docs[0])
# print(docs[0].page_content)