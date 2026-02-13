# 📚 VectorPocMinimal - Banco de Dados Vetorial Educacional

## 🎯 **O QUE É ESTE PROJETO?**

Este é um **banco de dados vetorial educacional** implementado do zero em C# (.NET 10) para ensinar os fundamentos de:

- ✅ **Vector Database** (Banco Vetorial)
- ✅ **RAG** (Retrieval Augmented Generation)
- ✅ **Word2Vec** (Embeddings semânticos com Machine Learning)
- ✅ **Busca Semântica** (encontrar textos por significado, não apenas palavras-chave)

> **⚠️ IMPORTANTE:** Este é um projeto **didático**! Em produção, use soluções robustas como Qdrant, Pinecone, Weaviate ou pgvector.

---

## 🧩 **ARQUITETURA DO SISTEMA**

```
┌──────────────────────────────────────────────────────────────────────┐
│                        FLUXO COMPLETO DO SISTEMA                     │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  1. DOCUMENTOS ORIGINAIS (texto simples)                             │
│          │                                                           │
│          ▼                                                           │
│  2. CHUNKING - Divisão em pedaços de ~220 caracteres                 │
│          │   └─ Com sobreposição de 60 chars (evita perda de info)   │
│          ▼                                                           │
│  3. WORD2VEC TRAINING - Aprendizado de embeddings semânticos         │
│          │   └─ Skip-gram com Negative Sampling (SGNS)               │
│          ▼                                                           │
│  4. EMBEDDING - Conversão texto → vetor de 100 números               │
│          │   └─ Palavras similares têm vetores próximos              │
│          ▼                                                           │
│  5. STORAGE - Armazenamento em memória + JSON                        │
│          │   └─ Cada chunk: ID + Texto + Vetor + Metadados           │
│          ▼                                                           │
│  6. SEARCH - Busca por similaridade (cosine similarity)              │
│          │   └─ Encontra chunks semanticamente similares             │
│          ▼                                                           │
│  7. RAG - Monta contexto para LLM responder perguntas                │
│          └─ Retrieve → Build Context → Generate Answer               │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 📂 **ESTRUTURA DO PROJETO**

```
VectorPocMinimal/
├── Program.cs            # Aplicação principal (RAG demo)
├── Word2VecModel.cs      # Implementação completa do Word2Vec
├── store_chunks.json     # Banco de dados persistido (gerado)
└── README.md             # Este arquivo
```

---

## 🔬 **COMPONENTES DETALHADOS**

### **1. Word2VecModel.cs - Aprendizado de Embeddings**

#### **O QUE É WORD2VEC?**
Word2Vec é um algoritmo de **Machine Learning** que aprende representações vetoriais de palavras baseado no princípio:

> *"Palavras que aparecem em contextos similares têm significados similares"*

**EXEMPLO:**
```
Texto: "O gato comeu peixe" e "O cachorro comeu ração"

Word2Vec aprende que:
- "gato" e "cachorro" são similares (ambos são sujeitos que comem)
- "peixe" e "ração" são similares (ambos são alimentos)
```

#### **ARQUITETURA: SKIP-GRAM**

```
INPUT (palavra central)  →  EMBEDDING  →  OUTPUT (palavras contexto)

Exemplo: "banco vetorial usado"
         ────────┬────────
                 ▼
         "vetorial" (palavra central)
                 │
         ┌───────┴───────┐
         ▼               ▼
      "banco"         "usado"
   (contexto -1)   (contexto +1)
```

#### **NEGATIVE SAMPLING - POR QUE USAR?**

**❌ SEM NEGATIVE SAMPLING:**
```csharp
// Para cada par (palavra, contexto):
//   Calcular softmax sobre TODO o vocabulário (10.000+ palavras)
//   → Complexidade: O(vocabulário) = MUITO LENTO!
```

**✅ COM NEGATIVE SAMPLING:**
```csharp
// Para cada par (palavra, contexto):
//   1 amostra POSITIVA:  (gato, felino)   → label=1 (aumenta similaridade)
//   15 amostras NEGATIVAS: (gato, avião), (gato, azul), ... → label=0 (diminui)
//   → Complexidade: O(k) onde k=15 = RÁPIDO!
```

#### **PRINCIPAIS MÉTODOS:**

| Método | O que faz | Por quê? |
|--------|-----------|----------|
| `BuildVocabulary()` | Conta frequências, cria word↔id mapping | Preparar dados para treinamento |
| `GenerateSkipgramPairs()` | Cria pares (palavra_central, contexto) | Dados de treino para o modelo |
| `Train()` | Otimiza embeddings com gradient descent | Aprender vetores semânticos |
| `GetWordVector()` | Retorna vetor de uma palavra | Embedding final da palavra |
| `EmbedText()` | Converte texto inteiro em vetor | Média dos embeddings das palavras |
| `GetMostSimilarWords()` | Encontra palavras similares | Validar qualidade do treinamento |

#### **PARÂMETROS IMPORTANTES:**

```csharp
var word2vec = new Word2VecModel(
    embeddingDim: 100,        // ← Tamanho do vetor (100 números por palavra)
                              //   Maior = mais expressivo, mas mais lento
    
    minCount: 2,              // ← Ignora palavras raras (freq < 2)
                              //   Reduz vocabulário e ruído
    
    windowSize: 5,            // ← Contexto de ±5 palavras
                              //   Maior = aprende relações mais distantes
    
    negativeSamples: 15,      // ← Número de palavras negativas por positiva
                              //   Paper original usa 5-20
    
    learningRate: 0.025f      // ← Taxa de aprendizado inicial
                              //   Diminui gradualmente durante treinamento
);
```

---

### **2. VectorStore - Banco de Dados Vetorial**

#### **O QUE É UM VECTOR DATABASE?**

É um banco especializado em armazenar e buscar **vetores** (arrays de números) por **similaridade**, não por igualdade exata.

**COMPARAÇÃO:**

| Banco Relacional (SQL) | Banco Vetorial |
|------------------------|----------------|
| `SELECT * WHERE nome = "João"` | `SELECT * WHERE cosine(vector, query_vector) > 0.8` |
| Busca exata | Busca por similaridade |
| Índice: B-Tree | Índice: HNSW, IVF |
| "João" ≠ "Joao" | "cachorro" ≈ "cão" |

#### **PRINCIPAIS MÉTODOS:**

| Método | O que faz | Por quê? |
|--------|-----------|----------|
| `AddDocument()` | Adiciona documento completo | Divide em chunks + vetoriza + armazena |
| `ChunkText()` | Divide texto em pedaços | Chunks menores = busca mais precisa |
| `Embed()` | Converte texto em vetor (100 floats) | Representação numérica para cálculo |
| `Search()` | Busca por similaridade | Encontra chunks semanticamente relevantes |
| `Save()` / `Load()` | Persistência em JSON | Não perder dados entre execuções |

#### **CHUNKING - POR QUE DIVIDIR?**

```
DOCUMENTO ORIGINAL (1000 caracteres):
"Qdrant é um banco vetorial usado para busca por similaridade. 
Em sistemas de RAG, você transforma documentos em embeddings..."

         ↓ CHUNKING (maxChars=220, overlap=60) ↓

┌─────────────────────────────────────────┐
│ CHUNK 0 (220 chars):                    │
│ "Qdrant é um banco vetorial usado para  │
│  busca por similaridade. Em sistemas    │
│  de RAG, você transforma..."            │
└─────────────────────────────────────────┘
           ↓ overlap de 60 chars ↓
┌─────────────────────────────────────────┐
│ CHUNK 1 (220 chars):                    │
│ "de RAG, você transforma documentos em  │
│  embeddings e salva no banco. Depois,   │
│  ao receber uma pergunta..."            │
└─────────────────────────────────────────┘
```

**VANTAGENS:**
- ✅ Busca mais **precisa** (retorna só a parte relevante)
- ✅ Melhor **contexto** para LLM (menos ruído)
- ✅ **Economia** de tokens (menos custo de API)

**TRADE-OFFS:**
- ⚖️ Chunks **pequenos** → Perde contexto geral
- ⚖️ Chunks **grandes** → Traz informação irrelevante

---

### **3. Program.cs - Aplicação RAG Demo**

#### **O QUE É RAG?**

**RAG** (Retrieval Augmented Generation) é uma técnica que combina:
1. **Retrieval**: Busca informação relevante em banco vetorial
2. **Augmented**: Aumenta o prompt do LLM com essa informação
3. **Generation**: LLM gera resposta baseada no contexto

```
┌─────────────────────────────────────────────────────────────┐
│                    FLUXO RAG COMPLETO                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  PERGUNTA: "Como funciona RAG?"                             │
│      ↓                                                      │
│  1. EMBEDDING DA PERGUNTA                                   │
│      "Como funciona RAG?" → [0.23, -0.56, 0.78, ...]        │
│      ↓                                                      │
│  2. BUSCA POR SIMILARIDADE (RETRIEVE)                       │
│      Calcula cosine(query_vec, chunk_vec) para cada chunk   │
│      Retorna top 6 chunks mais similares                    │
│      ↓                                                      │
│  3. FILTRO POR METADADOS (OPCIONAL)                         │
│      category=ai → só retorna chunks de IA                  │
│      ↓                                                      │
│  4. MONTAR CONTEXTO (AUGMENT)                               │
│      [Fonte: docA | chunk 2]                                │
│      RAG transforma documentos em embeddings...             │
│      [Fonte: docA | chunk 0]                                │
│      Qdrant é usado para busca vetorial...                  │
│      ↓                                                      │
│  5. ENVIAR PARA LLM (GENERATE)                              │
│      Prompt: "Pergunta: Como funciona RAG?                  │
│               Contexto: [chunks recuperados]                │
│               Responda com base no contexto."               │
│      ↓                                                      │
│  6. RESPOSTA DO LLM                                         │
│      "RAG funciona transformando documentos em embeddings   │
│       e buscando por similaridade vetorial..."              │
│      ↓                                                      │
│  7. CITAÇÕES (RASTREABILIDADE)                              │
│      Fontes: docA#chunk=2, docA#chunk=0                     │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

#### **CÓDIGO PRINCIPAL:**

```csharp
// 1. TREINAR WORD2VEC
word2vec.BuildVocabulary(documents);
word2vec.Train(documents, epochs: 5);

// 2. ADICIONAR DOCUMENTOS AO BANCO
store.AddDocument("docA", "Título", texto, metadata);

// 3. BUSCAR (RAG)
var results = store.Search(query, topK: 6, filter: {"category": "ai"});

// 4. MONTAR CONTEXTO
var context = Rag.BuildContext(results, maxChars: 900);

// 5. [Em produção] ENVIAR PARA LLM
// var response = await openai.CreateChatCompletion(context);
```

---

## 🔢 **MATEMÁTICA POR TRÁS DO SISTEMA**

### **1. SIMILARIDADE DO COSSENO**

**FÓRMULA:**
```
cosine(A, B) = (A · B) / (||A|| × ||B||)

Onde:
  A · B       = produto escalar (dot product)
  ||A||       = magnitude do vetor A
  ||B||       = magnitude do vetor B
```

**EXEMPLO:**
```csharp
Vector A = [0.8, 0.6, 0.0]  // "banco de dados"
Vector B = [0.6, 0.8, 0.0]  // "database"

A · B = (0.8 × 0.6) + (0.6 × 0.8) + (0.0 × 0.0) = 0.96

||A|| = √(0.8² + 0.6² + 0.0²) = 1.0
||B|| = √(0.6² + 0.8² + 0.0²) = 1.0

cosine(A, B) = 0.96 / (1.0 × 1.0) = 0.96  ← MUITO SIMILAR!
```

**INTERPRETAÇÃO:**
- `1.0` → Vetores idênticos
- `0.8` → Muito similares
- `0.0` → Ortogonais (sem relação)
- `-1.0` → Opostos

### **2. NORMALIZAÇÃO L2**

**POR QUE NORMALIZAR?**

Com vetores normalizados (||v|| = 1):
```csharp
// SEM normalização:
cosine(A, B) = (A · B) / (||A|| × ||B||)  // 4 operações

// COM normalização:
cosine(A, B) = A · B                      // 1 operação
```

**COMO NORMALIZAR:**
```csharp
void NormalizeL2(float[] vector) {
    // 1. Calcular magnitude
    float norm = √(Σ vector[i]²)
    
    // 2. Dividir cada elemento
    for (int i = 0; i < vector.Length; i++)
        vector[i] /= norm
}
```

### **3. GRADIENT DESCENT (WORD2VEC)**

**OBJETIVO:** Minimizar a loss function ajustando os embeddings

**LOSS (Binary Cross-Entropy):**
```
loss = -[label × log(pred) + (1-label) × log(1-pred)]

Onde:
  label = 1 (par positivo) ou 0 (par negativo)
  pred  = sigmoid(dot(W_in[word], W_out[context]))
```

**GRADIENTE:**
```
grad = pred - label

∂loss/∂W_in  = grad × W_out
∂loss/∂W_out = grad × W_in
```

**ATUALIZAÇÃO:**
```csharp
W_in[word]    -= learningRate × grad × W_out[context]
W_out[context] -= learningRate × grad × W_in[word]
```

---

## 🚀 **COMO USAR**

### **1. PRÉ-REQUISITOS**

- .NET 10 SDK instalado
- Visual Studio 2022+ ou VS Code

### **2. EXECUTAR**

```bash
# Clonar repositório
git clone <url-do-repo>
cd VectorPocMinimal

# Compilar e executar
dotnet run
```

### **3. PRIMEIRA EXECUÇÃO**

```
[Word2Vec] BuildVocabulary: Contando frequências...
[Word2Vec] Vocabulário criado com 87 palavras únicas
[Word2Vec] Train: Iniciando treinamento (5 épocas)...
[Word2Vec] Epoch 1/5 - LR=0.025000
[Word2Vec] Epoch 5/5 - LR=0.005000
[Word2Vec] Treinamento concluído!

Criado e salvo: store_chunks.json (chunks=9)
```

### **4. EXECUÇÕES SEGUINTES**

```
Carregado: store_chunks.json (chunks=9)
```

---

## 📊 **RESULTADOS ESPERADOS**

### **PERGUNTA 1:** "Explique rapidamente o que é RAG e por que chunking importa."

```
FILTRO: category=ai

--- CONTEXTO (o que iria para o LLM) ---
[Fonte: docA | chunk 2 | Guia rápido de Qdrant e RAG]
Qdrant é um banco vetorial usado para busca por similaridade. Em sistemas 
de RAG, você transforma documentos em embeddings e salva no banco. Depois, 
ao receber uma pergunta, você gera o embedding da pergunta e busca os 
vetores mais próximos.

[Fonte: docA | chunk 1 | Guia rápido de Qdrant e RAG]
A escolha de chunking influencia muito a qualidade, porque chunks grandes 
demais trazem ruído e chunks pequenos demais perdem contexto.

--- CITACOES ---
- docA#chunk=2
- docA#chunk=1
```

### **PERGUNTA 2:** "Como guardar vetores no PostgreSQL?"

```
FILTRO: category=db

--- CONTEXTO ---
[Fonte: docB | chunk 0 | Introdução a PostgreSQL e pgvector]
PostgreSQL é um banco relacional muito popular. Para busca vetorial dentro 
do Postgres, existe a extensão pgvector, que permite salvar vetores e 
consultar por similaridade.

--- CITACOES ---
- docB#chunk=0
```

---

## 🎓 **CONCEITOS APRENDIDOS**

### **1. EMBEDDINGS**
Representação numérica de texto onde palavras similares têm vetores próximos.

```
"gato"     → [0.8, 0.3, -0.5, ...]
"cachorro" → [0.7, 0.4, -0.4, ...]  ← PRÓXIMOS!
"avião"    → [-0.2, 0.9, 0.7, ...]  ← DISTANTE!
```

### **2. BUSCA VETORIAL vs. BUSCA POR PALAVRAS-CHAVE**

| Busca por Palavras | Busca Vetorial |
|--------------------|----------------|
| "banco de dados" encontra apenas textos com essas palavras exatas | "banco de dados" encontra também "database", "SGBD", "PostgreSQL" |
| `WHERE text LIKE '%banco%'` | `ORDER BY cosine(vector, query_vector)` |
| Sem entendimento semântico | Com compreensão de significado |

### **3. RAG vs. LLM Puro**

| LLM Puro | RAG |
|----------|-----|
| Limitado ao conhecimento de treinamento | Acesso a dados atualizados |
| Pode "alucinar" informações | Baseado em fatos do banco |
| Não sabe dados privados da empresa | Acessa documentos internos |
| Sem rastreabilidade | Citações verificáveis |

---

## 📁 **ESTRUTURA DO ARQUIVO store_chunks.json**

```json
[
  {
    "Id": "docA:0",
    "Text": "Qdrant é um banco vetorial usado para busca por similaridade...",
    "Vector": [
      0.12453, -0.34521, 0.56789, ..., 0.78123
    ],
    "Metadata": {
      "docId": "docA",
      "title": "Guia rápido de Qdrant e RAG",
      "category": "ai",
      "lang": "pt",
      "chunkIndex": "0"
    }
  },
  ...
]
```

**CAMPOS:**
- **Id**: Identificador único (`docId:chunkIndex`)
- **Text**: Texto original do chunk
- **Vector**: Array de 100 floats (embedding)
- **Metadata**: Metadados para filtros e rastreamento

---

## ⚙️ **PARÂMETROS AJUSTÁVEIS**

```csharp
// Word2Vec
const int WORD2VEC_DIM = 100;           // Dimensão dos embeddings
embeddingDim: 100,                      // Tamanho do vetor
minCount: 2,                            // Frequência mínima
windowSize: 5,                          // Janela de contexto
negativeSamples: 15,                    // Amostras negativas
learningRate: 0.025f,                   // Taxa de aprendizado

// Chunking
const int CHUNK_MAX_CHARS = 220;        // Tamanho do chunk
const int CHUNK_OVERLAP_CHARS = 60;     // Sobreposição

// RAG
const int TOP_CHUNKS = 6;               // Chunks retornados
const int MAX_CONTEXT_CHARS = 900;      // Limite de contexto
```

---

## 🔧 **MELHORIAS POSSÍVEIS (PARA PRODUÇÃO)**

### **1. ESCALABILIDADE**
- ❌ Busca linear: O(n) chunks
- ✅ Usar índice HNSW: O(log n)
- ✅ Bancos vetoriais: Qdrant, Pinecone, Weaviate

### **2. EMBEDDINGS**
- ❌ Word2Vec caseiro (100 dim)
- ✅ Sentence Transformers (384-768 dim)
- ✅ OpenAI embeddings (1536 dim)

### **3. PERSISTÊNCIA**
- ❌ JSON em arquivo
- ✅ PostgreSQL + pgvector
- ✅ Qdrant / Pinecone (cloud)

### **4. CHUNKING**
- ❌ Chunking fixo por caracteres
- ✅ Semantic chunking (por significado)
- ✅ Document-aware chunking (respeita estrutura)

### **5. INTEGRAÇÃO LLM**
```csharp
// Adicionar integração real
var openai = new OpenAIClient(apiKey);
var response = await openai.GetChatCompletionAsync(new() {
    Messages = [
        new("system", "Você é um assistente que responde com base no contexto."),
        new("user", $"Pergunta: {question}\n\nContexto:\n{context}")
    ]
});
```

---

## 📚 **REFERÊNCIAS E PRÓXIMOS PASSOS**

### **PAPERS IMPORTANTES:**
- [Efficient Estimation of Word Representations in Vector Space (Word2Vec)](https://arxiv.org/abs/1301.3781)
- [Distributed Representations of Words and Phrases (Negative Sampling)](https://arxiv.org/abs/1310.4546)

### **BANCOS VETORIAIS EM PRODUÇÃO:**
- [Qdrant](https://qdrant.tech/) - Open-source, Rust, altíssima performance
- [Pinecone](https://www.pinecone.io/) - Managed cloud service
- [Weaviate](https://weaviate.io/) - GraphQL + vector search
- [pgvector](https://github.com/pgvector/pgvector) - Extensão PostgreSQL

### **EMBEDDINGS AVANÇADOS:**
- [Sentence Transformers](https://www.sbert.net/)
- [OpenAI Embeddings API](https://platform.openai.com/docs/guides/embeddings)
- [Hugging Face Models](https://huggingface.co/models)

---

## 🎉 **CONCLUSÃO**

Você implementou um **banco de dados vetorial completo** com:
- ✅ Aprendizado de máquina (Word2Vec com Negative Sampling)
- ✅ Busca semântica (similaridade por cosseno)
- ✅ Sistema RAG funcional (retrieve + augment)
- ✅ Persistência e metadados
- ✅ Código 100% didático e comentado

Este é o **fundamento de sistemas modernos de IA** como ChatGPT + RAG, assistentes virtuais e motores de busca semântica! 🚀

---

## 📧 **CONTRIBUIÇÕES**

Sinta-se à vontade para:
- ⭐ Dar star no repositório
- 🐛 Reportar bugs
- 💡 Sugerir melhorias
- 🤝 Fazer fork e contribuir

**Desenvolvido com 💙 para aprendizado de IA e Vector Databases**
