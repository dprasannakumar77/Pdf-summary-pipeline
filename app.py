#Document-to-Summary Pipeline

# Step 1: Import necessary libraries
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain.chains.summarize import load_summarize_chain

# Step 2: Load the PDF document
pdf_path = r"C:\Users\ADMIN\OneDrive\Desktop\task 3\lighthouse_story.pdf"
loader = PyPDFLoader(pdf_path)

# Load all pages into a list of Document objects
docs = loader.load()

# Step 3: Split the document into chunks (if it's long)
# This prevents the model from hitting length limits
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,       # each chunk is 500 characters max
    chunk_overlap=50      # overlap between chunks to preserve context
)
chunks = splitter.split_documents(docs)

# Step 4: Load a pre-trained summarization model from Hugging Face
# 'distilbart-cnn-12-6' is small and good for summaries
pipe = pipeline(
    task="summarization",
    model="sshleifer/distilbart-cnn-12-6",
    max_length=250,        # max tokens in summary
    min_length=50,         # min tokens in summary
    do_sample=False        # deterministic output
)

# Wrap HuggingFace pipeline in a LangChain-compatible LLM object
llm = HuggingFacePipeline(pipeline=pipe)

# Step 5: Create a summarization chain using the "map_reduce" strategy
# - "map": summarize each chunk
# - "reduce": combine those summaries into one
chain = load_summarize_chain(llm, chain_type="map_reduce")

# Step 6: Run the summarization chain on the split chunks
summary = chain.run(chunks)
 
# Print the paragraph-style summary
print("\n--- Paragraph Summary ---\n")
print(summary)

# Step 7: Convert the paragraph summary to bullet points
# We'll add a bullet before each sentence for clarity
bullet_summary = "\n• " + summary.replace(". ", ".\n• ")

# Print the bullet-style summary
print("\n--- Bullet-Point Summary ---\n")
print(bullet_summary)

# Step 8: Save both versions to a text file
output_file = "summary.txt"
with open(output_file, "w", encoding="utf-8") as f:
    f.write("Paragraph Summary:\n")
    f.write(summary + "\n\n")
    f.write("Bullet-Point Summary:\n")
    f.write(bullet_summary)

print(f"\n Summary saved to {output_file}")
