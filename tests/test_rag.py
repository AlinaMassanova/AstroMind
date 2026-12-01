from src.rag import AstronomyRAG
from src.nlp import QuestionClassifier

rag = AstronomyRAG()
nlp = QuestionClassifier()
print('ASTROMIND — RAG TEST')
print('Indexed chunks:', len(rag.chunks))
print('Embedding shape:', rag.vectors.shape)

for question in [
    'What is the transit method?',
    'What is a habitable zone?',
    'When was TESS launched?',
    'What causes a false positive signal?',
    'How do I cook pancakes?',
]:
    intent = nlp.classify(question)
    result = rag.answer(question, category=intent['category'])
    print('\nQuestion:', question)
    print('NLP category:', intent['category'])
    print('Retrieved chunks:')
    for chunk in result['retrieved']:
        print(f"  {chunk['file']}: {chunk['similarity']:.3f}")
    print('Answer:', result['answer'])
    for source in result['sources']:
        print(f"  [{source['citation']}] {source['title']}: {source['source']}")
    print('-' * 50)
