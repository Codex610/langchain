from langchain_community.document_loaders import WebBaseLoader

url = "https://en.wikipedia.org/wiki/List_of_Indian_writers#top"
loader = WebBaseLoader(url)

docs = loader.lazy_load()

print(len(docs))
print(docs[0].page_content)