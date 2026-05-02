from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """Everything you have ever loved will one day be gone. Your favorite coffee shop will close,
the tree you climbed as a child will eventually fall, the people who made you who you are
will leave the world before or after you do. This is not a pessimistic observation. It is the
very condition that makes love possible.
If roses bloomed forever, we would stop noticing them. It is the knowledge that the flower
will wilt that makes us pause, bend toward it, breathe it in. Impermanence is not the enemy
of beauty. It is beauty's engine, the invisible mechanism that keeps us present in a world
that would otherwise blur into a kind of permanent, unnoticed backdrop.
Buddhist philosophy has understood this for over two thousand years. The concept of
anicca — impermanence — is one of the three marks of existence. Nothing that arises
persists unchanged. The self you were ten years ago is gone as surely as last summer's
rain. The self you will be ten years from now is not yet born. What remains is the flowing,
breathing, moment-to-moment awareness that witnesses the change"""

## Initialize the splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0
)

## Perform text splitting
chunks = splitter.split_text(text)

print(len(chunks))
print(chunks)