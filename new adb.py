import time
import uuid
import psutil
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
import pymupdf  # PyMuPDF

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct
from langchain_huggingface import HuggingFaceEmbeddings

# =========================
# 1. LOAD PDF (FIRST 30 PAGES)
# =========================
path = r"C:\Users\Vansh\Downloads\Gale_Encyclopedia_of_Medicine.pdf"

doc = pymupdf.open(path)

pages = []
for i in range(min(5, len(doc))):
    text = doc[i].get_text()
    pages.append(Document(page_content=text, metadata={"page": i}))

print("Pages loaded:", len(pages))

# =========================
# 2. SPLIT INTO CHUNKS
# =========================
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(pages)

texts = [c.page_content for c in chunks]

print("Chunks:", len(texts))

# =========================
# 3. EMBEDDINGS MODEL
# =========================
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

start_emb = time.time()
vectors = embedding_model.embed_documents(texts)
embedding_time = time.time() - start_emb

# =========================
# 4. QDRANT SETUP
# =========================
client = QdrantClient(url="http://localhost:6333")
collection = "rag_benchmark"

start_index = time.time()

client.recreate_collection(
    collection_name=collection,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
)

indexing_time = time.time() - start_index

# =========================
# 5. BATCH INSERTION (WITH TIME ANALYSIS)
# =========================
batch_size = 64

points = [
    PointStruct(
        id=str(uuid.uuid4()),
        vector=vectors[i],
        payload={"text": texts[i]}
    )
    for i in range(len(vectors))
]

batch_times = []
cumulative_times = []

start_insert = time.time()
cumulative = 0

for i in range(0, len(points), batch_size):
    batch = points[i:i+batch_size]

    batch_start = time.time()

    client.upsert(collection_name=collection, points=batch)

    batch_end = time.time()

    batch_time = batch_end - batch_start
    cumulative += batch_time

    batch_times.append(batch_time)
    cumulative_times.append(cumulative)

    print(f"Batch {i//batch_size + 1}: Time = {batch_time:.4f}s | Cumulative = {cumulative:.4f}s")

insertion_time = time.time() - start_insert

# =========================
# EXTRA BATCH METRICS
# =========================

# Throughput per batch (points/sec)
batch_throughput = [
    batch_size / t if t > 0 else 0 for t in batch_times
]

# Cumulative average time per batch
avg_time_per_batch = [
    cumulative_times[i] / (i + 1) for i in range(len(cumulative_times))
]

# Speed change between batches (delta time)
batch_time_diff = [0] + [
    batch_times[i] - batch_times[i - 1] for i in range(1, len(batch_times))
]

# Efficiency (inverse time)
batch_efficiency = [
    1 / t if t > 0 else 0 for t in batch_times
]

# =========================
# 6. MEMORY USAGE
# =========================
process = psutil.Process()
memory_usage = process.memory_info().rss / (1024 * 1024)

# =========================
# 7. UPDATE OPERATION
# =========================
start_update = time.time()

points[0].payload["text"] = "UPDATED TEXT"
client.upsert(collection_name=collection, points=[points[0]])

update_time = time.time() - start_update

# =========================
# 8. DELETE OPERATION
# =========================
start_delete = time.time()

client.delete(
    collection_name=collection,
    points_selector=[points[1].id]
)

delete_time = time.time() - start_delete

# =========================
# 9. QUERY + METRICS
# =========================
queries = [
"What is photosynthesis?",
"What is DNA?",
"What is a cell?",
"What is RNA?",
"What is mitosis?",
"What is meiosis?",
"What is a neuron?",
"What is blood pressure?",
"What is hypertension?",
"What is hypotension?",
"What is diabetes mellitus?",
"What is insulin?",
"What is the function of the heart?",
"What is the role of lungs?",
"What is hemoglobin?",
"What is anemia?",
"What is a virus?",
"What is a bacterium?",
"What is immunity?",
"What is vaccination?",
"What is cholesterol?",
"What is metabolism?",
"What is digestion?",
"What is the function of the liver?",
"What is kidney function?",
"What is urine?",
"What is osteoporosis?",
"What is arthritis?",
"What is cancer?",
"What is a tumor?",
"What is chemotherapy?",
"What is radiation therapy?",
"What is a hormone?",
"What is the endocrine system?",
"What is the nervous system?",
"What is the brain?",
"What is the spinal cord?",
"What is reflex action?",
"What is respiration?",
"What is oxygen transport?",
"What is carbon dioxide?",
"What is the circulatory system?",
"What is the immune system?",
"What is infection?",
"What is inflammation?",
"What is fever?",
"What is pain?",
"What is stress?",
"What is mental health?",
"What is depression?",
"What is anxiety?",
"What is schizophrenia?",
"What is bipolar disorder?",
"What is Alzheimer’s disease?",
"What is Parkinson’s disease?",
"What is epilepsy?",
"What is stroke?",
"What is heart attack?",
"What is angina?",
"What is arrhythmia?",
"What is asthma?",
"What is bronchitis?",
"What is pneumonia?",
"What is tuberculosis?",
"What is HIV?",
"What is AIDS?",
"What is hepatitis?",
"What is jaundice?",
"What is obesity?",
"What is malnutrition?",
"What is vitamin deficiency?",
"What is scurvy?",
"What is rickets?",
"What is dehydration?",
"What is electrolyte imbalance?",
"What is pH balance?",
"What is enzyme?",
"What is protein?",
"What is carbohydrate?",
"What is fat?",
"What is calorie?",
"What is BMI?",
"What is genetic disorder?",
"What is mutation?",
"What is gene therapy?",
"What is cloning?",
"What is stem cell?",
"What is organ transplantation?",
"What is dialysis?",
"What is anesthesia?",
"What is surgery?",
"What is diagnosis?",
"What is prognosis?",
"What is therapy?",
"What is rehabilitation?",
"What is public health?",
"What is epidemiology?",
"What is pandemic?",
"What is endemic?",
"What is hygiene?"
]

ground_truth = [
["Photosynthesis is the process by which green plants convert sunlight into chemical energy using carbon dioxide and water."],
["DNA is a molecule that carries genetic information used in growth, development, and reproduction."],
["A cell is the basic structural and functional unit of all living organisms."],
["RNA is a nucleic acid involved in protein synthesis and gene expression."],
["Mitosis is a type of cell division resulting in two identical daughter cells."],
["Meiosis is a cell division process that produces gametes with half the number of chromosomes."],
["A neuron is a specialized cell that transmits nerve impulses."],
["Blood pressure is the force exerted by circulating blood on vessel walls."],
["Hypertension is a condition characterized by high blood pressure."],
["Hypotension is abnormally low blood pressure."],
["Diabetes mellitus is a metabolic disorder characterized by high blood glucose levels."],
["Insulin is a hormone that regulates blood sugar levels."],
["The heart pumps blood throughout the body."],
["The lungs are responsible for gas exchange between oxygen and carbon dioxide."],
["Hemoglobin is a protein in red blood cells that carries oxygen."],
["Anemia is a condition marked by a deficiency of red blood cells or hemoglobin."],
["A virus is a microscopic infectious agent that replicates inside host cells."],
["A bacterium is a single-celled microorganism."],
["Immunity is the body’s ability to resist infection."],
["Vaccination is the administration of antigenic material to stimulate immunity."],
["Cholesterol is a lipid molecule essential for cell membranes and hormone production."],
["Metabolism refers to chemical processes that maintain life."],
["Digestion is the breakdown of food into absorbable components."],
["The liver processes nutrients and detoxifies harmful substances."],
["The kidneys filter blood and produce urine."],
["Urine is a liquid waste product excreted by the kidneys."],
["Osteoporosis is a condition of weakened bones."],
["Arthritis is inflammation of joints."],
["Cancer is uncontrolled cell growth."],
["A tumor is an abnormal mass of tissue."],
["Chemotherapy is the use of drugs to treat cancer."],
["Radiation therapy uses radiation to kill cancer cells."],
["A hormone is a signaling molecule released by glands."],
["The endocrine system regulates hormones in the body."],
["The nervous system controls body functions and responses."],
["The brain is the central organ of the nervous system."],
["The spinal cord transmits signals between brain and body."],
["Reflex action is an automatic response to stimuli."],
["Respiration is the process of breathing and gas exchange."],
["Oxygen transport refers to movement of oxygen in blood."],
["Carbon dioxide is a waste gas produced by metabolism."],
["The circulatory system transports blood and nutrients."],
["The immune system defends against pathogens."],
["Infection is invasion by microorganisms."],
["Inflammation is the body’s response to injury."],
["Fever is an elevated body temperature."],
["Pain is an unpleasant sensory experience."],
["Stress is a physical or emotional response to demands."],
["Mental health refers to emotional and psychological well-being."],
["Depression is a mood disorder causing persistent sadness."],
["Anxiety is excessive worry or fear."],
["Schizophrenia is a disorder affecting thinking and perception."],
["Bipolar disorder causes mood swings."],
["Alzheimer’s disease is a progressive neurodegenerative disorder."],
["Parkinson’s disease affects movement due to dopamine loss."],
["Epilepsy is a neurological disorder causing seizures."],
["Stroke occurs when blood flow to the brain is interrupted."],
["Heart attack is blockage of blood flow to heart muscle."],
["Angina is chest pain due to reduced blood flow."],
["Arrhythmia is irregular heartbeat."],
["Asthma is a condition causing airway inflammation."],
["Bronchitis is inflammation of bronchial tubes."],
["Pneumonia is infection of the lungs."],
["Tuberculosis is a bacterial lung infection."],
["HIV attacks the immune system."],
["AIDS is the advanced stage of HIV infection."],
["Hepatitis is inflammation of the liver."],
["Jaundice is yellowing of skin due to bilirubin."],
["Obesity is excess body fat."],
["Malnutrition is lack of proper nutrition."],
["Vitamin deficiency is insufficient vitamins in the body."],
["Scurvy is caused by vitamin C deficiency."],
["Rickets is caused by vitamin D deficiency."],
["Dehydration is loss of body fluids."],
["Electrolyte imbalance is abnormal ion levels."],
["pH balance refers to acidity or alkalinity."],
["An enzyme is a biological catalyst."],
["Protein is a macromolecule made of amino acids."],
["Carbohydrates are energy-providing molecules."],
["Fat is a lipid used for energy storage."],
["Calorie is a unit of energy."],
["BMI is a measure of body fat based on height and weight."],
["A genetic disorder is caused by DNA abnormalities."],
["Mutation is a change in DNA sequence."],
["Gene therapy modifies genes to treat disease."],
["Cloning produces identical genetic copies."],
["Stem cells can differentiate into various cell types."],
["Organ transplantation replaces damaged organs."],
["Dialysis removes waste from blood."],
["Anesthesia prevents pain during procedures."],
["Surgery is a medical procedure involving incisions."],
["Diagnosis identifies a disease."],
["Prognosis predicts disease outcome."],
["Therapy is treatment of disease."],
["Rehabilitation restores function."],
["Public health focuses on population health."],
["Epidemiology studies disease patterns."],
["Pandemic is global disease spread."],
["Endemic is disease confined to a region."],
["Hygiene is maintaining cleanliness to prevent disease."]
]



def eval_metrics(results, ground_truth):
    retrieved_texts = [r.payload.get("text") for r in results.points]

    gt_embedding = embedding_model.embed_query(ground_truth[0])
    retrieved_embeddings = embedding_model.embed_documents(retrieved_texts)

    sims = cosine_similarity([gt_embedding], retrieved_embeddings)[0]

    # threshold-based match
    tp = sum(s > 0.5 for s in sims)

    fp = len(sims) - tp
    fn = 1 if tp == 0 else 0

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    return precision, recall

latencies = []
precisions = []
recalls = []

start_total = time.time()

for i, q in enumerate(queries):
    q_vec = embedding_model.embed_query(q)

    start = time.time()

    results = client.query_points(
        collection_name=collection,
        query=q_vec,
        limit=5
    )

    latencies.append(time.time() - start)

    p, r = eval_metrics(results, ground_truth[i])
    precisions.append(p)
    recalls.append(r)

total_time = time.time() - start_total
throughput = len(queries) / total_time

# =========================
# 🔥 EXTRA: INDEXING (REAL INSERT INDEX BUILD TIME)
# =========================
# (Qdrant indexing happens during insert, so we simulate post-insert optimization time)

start_real_index = time.time()

client.update_collection(
    collection_name=collection,
    optimizer_config={"indexing_threshold": 0}
)

real_indexing_time = time.time() - start_real_index


# =========================
# 🔥 EXTRA: BATCH UPDATE ANALYSIS
# =========================
update_batch_times = []

for i in range(0, len(points), batch_size):
    batch = points[i:i+batch_size]

    # modify payload
    for p in batch:
        p.payload["text"] = p.payload["text"] + " updated"

    start = time.time()

    client.upsert(collection_name=collection, points=batch)

    end = time.time()

    update_batch_times.append(end - start)


# =========================
# 🔥 EXTRA: BATCH DELETE ANALYSIS
# =========================
delete_batch_times = []

for i in range(0, len(points), batch_size):
    batch_ids = [p.id for p in points[i:i+batch_size]]

    start = time.time()

    client.delete(
        collection_name=collection,
        points_selector=batch_ids
    )

    end = time.time()

    delete_batch_times.append(end - start)

# =========================
# 10. PRINT RESULTS
# =========================
print("\n===== FINAL METRICS =====")

print("Embedding Time:", embedding_time)
print("Indexing Time:", indexing_time)
print("Insertion Time:", insertion_time)
print("Update Time:", update_time)
print("Delete Time:", delete_time)

print("\nSystem Metrics:")
print("Memory Usage (MB):", memory_usage)
print("Avg Latency:", np.mean(latencies))
print("Throughput (queries/sec):", throughput)

print("\nRetrieval Metrics:")
print("Precision@5:", np.mean(precisions))
print("Recall@5:", np.mean(recalls))
print("Real Indexing Time:", real_indexing_time)
# =========================
# 11. PLOTS
# =========================

# Operation time comparison
plt.figure()
plt.bar(
    ["Embed", "Index", "Insert", "Update", "Delete"],
    [embedding_time, indexing_time, insertion_time, update_time, delete_time]
)
plt.title("Operation Times")
plt.ylabel("Seconds")
plt.show()

# Latency plot
plt.figure()
plt.plot([i for i in range(len(latencies))], latencies)
plt.title("Query Latency")
plt.xlabel("Query Index")
plt.ylabel("Time (s)")
plt.show()

# Latency plot 1 (scatter)
plt.figure()
plt.scatter([i for i in range(len(latencies))], latencies)
plt.title("Query Latency")
plt.xlabel("Query Index")
plt.ylabel("Time (s)")
plt.show()

# Precision vs Recall
plt.figure()
plt.plot(precisions, label="Precision")
plt.plot(recalls, label="Recall")
plt.legend()
plt.title("Precision vs Recall")
plt.xlabel("Query Index")
plt.ylabel("Score")
plt.show()

# Throughput vs Memory
plt.figure()
plt.bar(["Throughput", "Memory"], [throughput, memory_usage])
plt.title("Throughput vs Memory")
plt.show()

# =========================
# ALL BATCH-WISE PLOTS
# =========================

# 1. Individual Batch Time
plt.figure()
plt.plot(batch_times, marker='o')
plt.title("Batch-wise Insertion Time")
plt.xlabel("Batch Number")
plt.ylabel("Time (s)")
plt.grid()
plt.show()

# 2. Cumulative Time
plt.figure()
plt.plot(cumulative_times, marker='o')
plt.title("Cumulative Insertion Time")
plt.xlabel("Batch Number")
plt.ylabel("Total Time (s)")
plt.grid()
plt.show()

# 3. Throughput per Batch
plt.figure()
plt.plot(batch_throughput, marker='o')
plt.title("Batch-wise Throughput (points/sec)")
plt.xlabel("Batch Number")
plt.ylabel("Throughput")
plt.grid()
plt.show()

# 4. Average Time per Batch
plt.figure()
plt.plot(avg_time_per_batch, marker='o')
plt.title("Average Time per Batch")
plt.xlabel("Batch Number")
plt.ylabel("Time (s)")
plt.grid()
plt.show()

# 5. Batch Time Difference (Stability)
plt.figure()
plt.plot(batch_time_diff, marker='o')
plt.title("Batch Time Difference (Δ Time)")
plt.xlabel("Batch Number")
plt.ylabel("Time Difference (s)")
plt.grid()
plt.show()

# 6. Batch Efficiency (1 / Time)
plt.figure()
plt.plot(batch_efficiency, marker='o')
plt.title("Batch Efficiency (1 / Time)")
plt.xlabel("Batch Number")
plt.ylabel("Efficiency")
plt.grid()
plt.show()

# 7. Combined Plot (Time vs Throughput)
plt.figure()
plt.plot(batch_times, label="Time")
plt.plot(batch_throughput, label="Throughput")
plt.legend()
plt.title("Batch Time vs Throughput")
plt.xlabel("Batch Number")
plt.ylabel("Value")
plt.grid()
plt.show()

# 8. Scatter Plot (Time vs Throughput relation)
plt.figure()
plt.scatter(batch_times, batch_throughput)
plt.title("Time vs Throughput Relationship")
plt.xlabel("Batch Time (s)")
plt.ylabel("Throughput")
plt.grid()
plt.show()

# =========================
# 🔥 UPDATE TIME (INDIVIDUAL + BATCH)
# =========================

plt.figure()
plt.bar(["Single Update"], [update_time])
plt.title("Single Update Time")
plt.ylabel("Seconds")
plt.show()

plt.figure()
plt.plot(update_batch_times, marker='o')
plt.title("Batch-wise Update Time")
plt.xlabel("Batch Number")
plt.ylabel("Time (s)")
plt.grid()
plt.show()


# =========================
# 🔥 DELETE TIME (INDIVIDUAL + BATCH)
# =========================

plt.figure()
plt.bar(["Single Delete"], [delete_time])
plt.title("Single Delete Time")
plt.ylabel("Seconds")
plt.show()

plt.figure()
plt.plot(delete_batch_times, marker='o')
plt.title("Batch-wise Delete Time")
plt.xlabel("Batch Number")
plt.ylabel("Time (s)")
plt.grid()
plt.show()



plt.figure(figsize=(6,4))

plt.bar(
    ["Real Indexing Time"],
    [real_indexing_time]
)

plt.title("Qdrant Real Indexing Time")
plt.ylabel("Time (seconds)")
plt.grid(axis='y')

plt.show()
# =========================
# 🔥 COMBINED OPERATIONS COMPARISON
# =========================

plt.figure()
plt.bar(
    ["Insert", "Update", "Delete", "Index"],
    [insertion_time, np.mean(update_batch_times), np.mean(delete_batch_times), real_indexing_time]
)
plt.title("All Operations Comparison")
plt.ylabel("Seconds")
plt.show()


# =========================
# 🔥 BATCH COMPARISON (INSERT vs UPDATE vs DELETE)
# =========================

plt.figure()
plt.plot(batch_times, label="Insert")
plt.plot(update_batch_times, label="Update")
plt.plot(delete_batch_times, label="Delete")
plt.legend()
plt.title("Batch-wise Operation Comparison")
plt.xlabel("Batch Number")
plt.ylabel("Time (s)")
plt.grid()
plt.show()