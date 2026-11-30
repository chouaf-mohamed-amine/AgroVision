from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from knowledge_base import knowledge_base


# Prepare disease documents
disease_names = list(knowledge_base.keys())

documents = [
    f"""
    {disease.replace('Tomato___', '').replace('_', ' ')}
    {info['symptoms']}
    {info['causes']}
    {info['management']}
    """
    for disease, info in knowledge_base.items()
]


# Create TF-IDF vectors
vectorizer = TfidfVectorizer()
document_vectors = vectorizer.fit_transform(documents)


# Retrieve relevant information
def retrieve_information(question, top_k=3):

    question_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        question_vector,
        document_vectors
    ).flatten()

    best_indices = scores.argsort()[-top_k:][::-1]

    results = []

    for index in best_indices:
        results.append({
            "disease": disease_names[index],
            "information": documents[index],
            "score": float(scores[index])
        })

    return results