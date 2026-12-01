"""Run the 20-question evaluation; correctness must be reviewed by a human."""
import csv
import json
import time
from pathlib import Path
from src.rag import AstronomyRAG
from src.nlp import QuestionClassifier

ROOT = Path(__file__).resolve().parent

def main():
    with (ROOT / 'rag_questions.csv').open(encoding='utf-8', newline='') as f:
        questions = list(csv.DictReader(f))
    rag, nlp = AstronomyRAG(), QuestionClassifier()
    out = ROOT / 'rag_evaluation_results.csv'
    fields = list(questions[0]) + ['nlp_category', 'nlp_score', 'actual_answer', 'retrieved_files', 'cited_sources', 'expected_file_retrieved', 'elapsed_seconds', 'error', 'answer_correct_0_or_1', 'source_correct_0_or_1', 'review_notes']
    with out.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for q in questions:
            start = time.monotonic()
            row = dict(q)
            try:
                n = nlp.classify(q['question'])
                result = rag.answer(q['question'], category=n['category'])
                files = [c['file'] for c in result['retrieved']]
                row.update(nlp_category=n['category'], nlp_score=n['confidence'], actual_answer=result['answer'], retrieved_files='; '.join(files), cited_sources=json.dumps([{'file': c['file'], 'source': c['source']} for c in result['sources']], ensure_ascii=False), expected_file_retrieved=int(q['expected_file'] in files))
            except Exception as e:
                row['error'] = str(e)
            row['elapsed_seconds'] = round(time.monotonic()-start, 2)
            writer.writerow(row)
            f.flush()
            print(f"{q['id']}/20 {q['question']}\n{row.get('actual_answer', row.get('error', ''))}\n", flush=True)
    print(f'Saved: {out}. Review answers and cited sources manually; no correctness score has been assigned.')

if __name__ == '__main__':
    main()
