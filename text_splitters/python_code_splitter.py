from langchain_text_splitters import RecursiveCharacterTextSplitter,Language

text = """
# 🚀 Random Markdown Playground

## ✨ Section: Text Styles

**Bold Text**  
*Italic Text*  
~~Strikethrough~~  
`Inline code example`

---

## 📋 Section: Lists

### Unordered List
- Apple 🍎
- Banana 🍌
- Cherry 🍒

### Ordered List
1. First step
2. Second step
3. Third step

---

## 🔗 Section: Links

- Visit [OpenAI](https://openai.com)
- Visit [GitHub](https://github.com)

---

## 🖼️ Section: Image

![Random Image](https://picsum.photos/200)

---

## 💻 Section: Code Block

```python
def greet(name):
    return f"Hello, {name}!"

print(greet("Rajnish"))
"""

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN,
    chunk_size = 300,
    chunk_overlap = 0
)

chunks = splitter.split_text(text)

print(len(chunks))
print(chunks[0])