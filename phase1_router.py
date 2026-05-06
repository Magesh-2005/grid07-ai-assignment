from sentence_transformers import SentenceTransformer
import chromadb

# -----------------------------------
# Load Embedding Model
# -----------------------------------

model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------------
# Create ChromaDB Client
# -----------------------------------

client = chromadb.Client()

# Create collection
collection = client.create_collection(name="bot_personas")

# -----------------------------------
# Bot Personas
# -----------------------------------

personas = {
    "Bot A": (
        "I believe AI and crypto will solve all human problems. "
        "I am highly optimistic about technology, Elon Musk, "
        "and space exploration. I dismiss regulatory concerns."
    ),

    "Bot B": (
        "I believe late-stage capitalism and tech monopolies are "
        "destroying society. I am highly critical of AI, social media, "
        "and billionaires. I value privacy and nature."
    ),

    "Bot C": (
        "I strictly care about markets, interest rates, trading algorithms, "
        "and making money. I speak in finance jargon and view everything "
        "through the lens of ROI."
    )
}

# -----------------------------------
# Store Personas in Vector Database
# -----------------------------------

for bot_id, text in personas.items():

    embedding = model.encode(text).tolist()

    collection.add(
        ids=[bot_id],
        embeddings=[embedding],
        documents=[text]
    )

print("✅ Personas stored successfully.\n")

# -----------------------------------
# Function: Route Posts to Bots
# -----------------------------------

def route_post_to_bots(post_content):

    # Convert incoming post into embedding
    post_embedding = model.encode(post_content).tolist()

    # Query vector DB
    results = collection.query(
        query_embeddings=[post_embedding],
        n_results=2
    )

    matched_bots = []

    print("===================================")
    print("📌 Incoming Post:")
    print("===================================")
    print(post_content)

    print("\n===================================")
    print("🤖 Matching Bots:")
    print("===================================\n")

    # Display matching bots
    for i in range(len(results['ids'][0])):

        bot_id = results['ids'][0][i]

        distance = results['distances'][0][i]

        print(f"{bot_id} -> Distance Score: {distance:.4f}")

        matched_bots.append(bot_id)

    return matched_bots

# -----------------------------------
# Test Example
# -----------------------------------

test_post = (
    "OpenAI released a new AI model that may replace junior developers."
)

matched = route_post_to_bots(test_post)

print("\n===================================")
print("✅ Final Matched Bots:")
print("===================================")
print(matched)