from deepeval.dataset.dataset import EvaluationDataset
from deepeval.test_case.llm_test_case import LLMTestCase
from dotenv import load_dotenv
from pathlib import Path
from rag_workflow import graph

load_dotenv()

#create paths
ROOT=Path(__file__).parent
GOLDEN_PATH=ROOT/"datasets"/"goldens"/"golden_dataset.json"
EVALUATION_DATA_DIR=GOLDEN_PATH.parent.parent/"eval_dataset"

#create dir
EVALUATION_DATA_DIR.mkdir(parents=True, exist_ok=True)

#Evaulation dataset
dataset=EvaluationDataset()
dataset.add_goldens_from_json_file(
    file_path=GOLDEN_PATH
)

for golden in dataset.golden:
    final_state=graph.invoke({"query":golden.input})
    test_case=LLMTestCase(
        input=golden.input,
        actual_output=final_state.get("response"),
        expected_output=golden.expected_output,
        retrieved_context=[doc.page_content for doc in final_state.get("retrived_docs")]
    )
    dataset.add_test_case(test_case=test_case)

dataset.save_as(file_type='json', directory=EVALUATION_DATA_DIR,
                file_name="evaluation_dataset",
                include_test_cases=True)
