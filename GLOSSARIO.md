# 📖 GLOSSÁRIO - Termos Técnicos

## A

### **AUGMENTED (em RAG)**
A segunda parte de RAG (Retrieval **Augmented** Generation). Significa "aumentar" o prompt do LLM com contexto relevante recuperado do banco vetorial.

**Exemplo:**
```
Prompt original:    "Como funciona RAG?"
Prompt augmentado:  "Como funciona RAG?
                     
                     Contexto:
                     RAG transforma documentos em embeddings..."
```

---

## B

### **BATCH (Lote)**
Grupo de exemplos processados juntos durante o treinamento. No Word2Vec, processamos pares um por vez (batch size = 1).

### **BINARY CROSS-ENTROPY**
Função de loss usada para problemas de classificação binária. No Word2Vec, classifica se um par (palavra, contexto) é válido (1) ou não (0).

**Fórmula:**
```
loss = -[y × log(pred) + (1-y) × log(1-pred)]
```

---

## C

### **CHUNKING**
Processo de dividir documentos longos em pedaços menores (chunks) para armazenamento e busca mais eficientes.

**Por quê?**
- Busca mais precisa (só a parte relevante)
- Economia de tokens (menos custo com LLM)
- Melhor contexto (menos ruído)

### **CORPUS**
Conjunto de documentos/textos usados para treinar o modelo.

**Exemplo:**
```csharp
var corpus = new List<string> { docA, docB, docC };
```

### **COSINE SIMILARITY (Similaridade do Cosseno)**
Métrica que mede o ângulo entre dois vetores. Quanto menor o ângulo, mais similares são os vetores.

**Fórmula:**
```
cosine(A, B) = (A · B) / (||A|| × ||B||)
```

**Resultado:**
- `1.0` → Idênticos (ângulo 0°)
- `0.0` → Ortogonais (ângulo 90°)
- `-1.0` → Opostos (ângulo 180°)

---

## D

### **DOT PRODUCT (Produto Escalar)**
Operação matemática que multiplica elementos correspondentes de dois vetores e soma os resultados.

**Fórmula:**
```
dot(A, B) = A[0]×B[0] + A[1]×B[1] + ... + A[n]×B[n]
```

**Exemplo:**
```
A = [0.8, 0.6, 0.0]
B = [0.6, 0.8, 0.0]

dot(A, B) = (0.8×0.6) + (0.6×0.8) + (0.0×0.0) = 0.96
```

### **DIMENSIONALITY (Dimensionalidade)**
Número de elementos em um vetor (embedding).

**Exemplos:**
- Word2Vec neste projeto: 100 dimensões
- BERT: 768 dimensões
- GPT embeddings: 1536 dimensões

---

## E

### **EMBEDDING**
Representação numérica (vetor) de uma palavra, frase ou documento. Embeddings capturam significado semântico.

**Exemplo:**
```
"gato"     → [0.8, 0.3, -0.5, 0.2, ...]
"cachorro" → [0.7, 0.4, -0.4, 0.3, ...]  ← SIMILARES!
```

### **EPOCH (Época)**
Uma passagem completa por todos os dados de treinamento. Treinar por 5 epochs = ver os dados 5 vezes.

**Por quê?**
- Mais epochs = modelo aprende melhor
- Muitas epochs = overfitting (decorar dados)

---

## F

### **FILTER (Filtro de Metadados)**
Restrição aplicada na busca para retornar apenas chunks com certos metadados.

**Exemplo:**
```csharp
var filter = new() { ["category"] = "ai" };
// Retorna APENAS chunks com category=ai
```

---

## G

### **GRADIENT DESCENT (Descida de Gradiente)**
Algoritmo de otimização que ajusta parâmetros do modelo para minimizar a loss function.

**Analogia:**
Imagine descendo uma montanha no escuro. O gradiente te diz qual direção descer mais rápido.

**Atualização:**
```
parâmetro_novo = parâmetro_antigo - learningRate × gradiente
```

---

## H

### **HNSW (Hierarchical Navigable Small World)**
Algoritmo de indexação para busca aproximada de vizinhos mais próximos (ANN). Usado por bancos vetoriais em produção (Qdrant, Pinecone).

**Por quê?**
- Busca linear: O(n) - lento para milhões de vetores
- HNSW: O(log n) - muito mais rápido!

---

## I

### **IDF (Inverse Document Frequency)**
Parte do TF-IDF. Mede quão rara é uma palavra no corpus.

**Fórmula:**
```
IDF(palavra) = log(total_documentos / documentos_com_palavra)
```

**Interpretação:**
- Palavra rara (ex: "Qdrant") → IDF alto
- Palavra comum (ex: "o", "de") → IDF baixo

---

## L

### **L2 NORMALIZATION (Normalização L2)**
Ajusta um vetor para ter magnitude (norma) igual a 1.

**Fórmula:**
```
v_normalized[i] = v[i] / ||v||

onde ||v|| = √(v[0]² + v[1]² + ... + v[n]²)
```

**Por quê?**
Com vetores normalizados: `cosine(A, B) = dot(A, B)` (mais rápido!)

### **LEARNING RATE (Taxa de Aprendizado)**
Controla o tamanho dos passos na descida de gradiente.

**Valores típicos:**
- Alto (0.1): Converge rápido, pode oscilar
- Ideal (0.025): Balanço velocidade/estabilidade
- Baixo (0.001): Lento, mas muito estável

### **LOSS FUNCTION (Função de Perda)**
Métrica que quantifica o "erro" do modelo. Objetivo do treinamento é minimizar a loss.

**No Word2Vec:**
```
loss = -[label × log(pred) + (1-label) × log(1-pred)]
```

---

## M

### **METADATA (Metadados)**
Informações adicionais sobre um chunk (categoria, fonte, data, etc.).

**Exemplo:**
```json
{
  "docId": "docA",
  "title": "Guia de RAG",
  "category": "ai",
  "lang": "pt",
  "chunkIndex": "0"
}
```

**Uso:**
- Filtros de busca
- Rastreabilidade
- Organização

### **MINCOUNT**
Frequência mínima para uma palavra ser incluída no vocabulário. Palavras mais raras são descartadas.

**Exemplo:**
```
minCount = 2
"qdrant" aparece 3 vezes → INCLUÍDA
"typo" aparece 1 vez → DESCARTADA
```

---

## N

### **NEGATIVE SAMPLING**
Técnica para treinar Word2Vec de forma eficiente. Em vez de calcular softmax sobre todo vocabulário, usa apenas k amostras negativas.

**Comparação:**
```
❌ Softmax:          O(vocabulário) = 10.000+ cálculos
✅ Negative Sampling: O(k) = 15 cálculos
```

**Exemplo:**
```
Par positivo:  (gato, felino)  label=1
Pares negativos: (gato, avião)   label=0
                 (gato, azul)    label=0
                 ...
```

---

## O

### **OVERLAP (Sobreposição)**
Quantidade de caracteres compartilhados entre chunks consecutivos.

**Por quê?**
Evita perder informação importante na fronteira entre chunks.

**Exemplo (overlap=60):**
```
Chunk 0: "...busca por similaridade. Em sistemas de RAG..."
Chunk 1: "...similaridade. Em sistemas de RAG, você transforma..."
         └────────overlap de 60 chars────────┘
```

---

## P

### **PERSISTENCE (Persistência)**
Armazenamento de dados em disco para não perder entre execuções do programa.

**Neste projeto:**
- `store_chunks.json` - Chunks com vetores
- Evita treinar Word2Vec novamente (15s → 0.1s!)

---

## R

### **RAG (Retrieval Augmented Generation)**
Técnica que combina busca vetorial + LLM para gerar respostas baseadas em contexto recuperado.

**Fluxo:**
```
1. RETRIEVE:  Busca chunks relevantes
2. AUGMENT:   Monta contexto para LLM
3. GENERATE:  LLM gera resposta
```

**Vantagens:**
- Dados atualizados
- Informação privada
- Menos alucinação

### **RANK (Ranking)**
Ordenar resultados de busca por relevância (score de similaridade).

**Exemplo:**
```
Chunk A: score=0.95 ← 1º lugar
Chunk B: score=0.78 ← 2º lugar
Chunk C: score=0.42 ← 3º lugar
```

---

## S

### **SEMANTIC SEARCH (Busca Semântica)**
Busca baseada em **significado**, não apenas palavras-chave exatas.

**Comparação:**
```
❌ Keyword Search:   "banco" NÃO encontra "database"
✅ Semantic Search:  "banco" ENCONTRA "database" (vetores próximos!)
```

### **SGNS (Skip-Gram with Negative Sampling)**
Variante do Word2Vec que usa Skip-gram + Negative Sampling. É o que implementamos neste projeto!

### **SIGMOID**
Função de ativação que mapeia qualquer número para intervalo [0, 1].

**Fórmula:**
```
sigmoid(x) = 1 / (1 + e^(-x))
```

**Interpretação:**
- `sigmoid(0)` = 0.5 (incerto)
- `sigmoid(x >> 0)` ≈ 1 (confiante que sim)
- `sigmoid(x << 0)` ≈ 0 (confiante que não)

### **SKIP-GRAM**
Arquitetura de Word2Vec que prevê palavras de **contexto** dada uma palavra **central**.

**Exemplo:**
```
Texto: "banco vetorial usado"
       ──────┬──────
             ▼
      "vetorial" (palavra central)
             │
       ┌─────┴─────┐
       ▼           ▼
    "banco"     "usado"
   (contexto)  (contexto)
```

---

## T

### **TF-IDF (Term Frequency - Inverse Document Frequency)**
Técnica estatística para ponderar palavras por importância.

**Fórmula:**
```
TF-IDF = (frequência da palavra no doc) × log(total docs / docs com palavra)
```

**Limitações:**
- ❌ Não aprende semântica
- ❌ "banco" ≠ "database"
- ❌ Não entende sinônimos

### **TOKEN**
Unidade básica de texto (geralmente uma palavra).

**Exemplo:**
```
Texto:   "Qdrant é um banco vetorial"
Tokens:  ["qdrant", "é", "um", "banco", "vetorial"]
```

### **TOP-K**
Retornar apenas os K resultados mais relevantes.

**Exemplo:**
```
topK = 6
→ Retorna os 6 chunks com maior score de similaridade
```

---

## V

### **VECTOR (Vetor)**
Array de números que representa uma palavra, frase ou documento.

**Exemplo:**
```
"gato" → [0.8, 0.3, -0.5, 0.2, 0.1, ..., 0.6]  ← 100 números
```

### **VECTOR DATABASE (Banco Vetorial)**
Banco de dados especializado em armazenar e buscar vetores por similaridade.

**Exemplos:**
- Qdrant
- Pinecone
- Weaviate
- pgvector (PostgreSQL)

**Diferença de SQL:**
```
SQL:         SELECT * WHERE nome = "João"     (igualdade exata)
Vector DB:   SELECT * WHERE cosine(vec, query) > 0.8  (similaridade)
```

### **VOCABULARY (Vocabulário)**
Conjunto de palavras únicas conhecidas pelo modelo.

**Exemplo:**
```
vocab = {"qdrant": 0, "banco": 1, "vetorial": 2, ...}
```

---

## W

### **WINDOW SIZE (Tamanho da Janela)**
Quantas palavras considerar ao redor de uma palavra central no Skip-gram.

**Exemplo (windowSize=2):**
```
Texto: "Qdrant é um banco vetorial usado para busca"

Janela para "banco":
  [é, um, banco, vetorial, usado]
   ↑      ↑        ↑        ↑
  -2     -1    CENTRAL    +1       +2
```

### **WORD2VEC**
Algoritmo de Machine Learning que aprende embeddings de palavras baseado em contexto.

**Ideia central:**
> "Palavras que aparecem em contextos similares têm significados similares"

**Variantes:**
- **Skip-gram**: Palavra central → contexto (implementado aqui)
- **CBOW**: Contexto → palavra central

---

## Símbolos Matemáticos

| Símbolo | Nome | Significado |
|---------|------|-------------|
| `·` | Dot product | Produto escalar |
| `||v||` | Norm | Magnitude do vetor v |
| `∇` | Nabla | Gradiente (derivadas parciais) |
| `Σ` | Sigma | Somatório |
| `log` | Logaritmo | Geralmente base natural (ln) |
| `e` | Euler | Constante ≈ 2.718 |
| `≈` | Aproximadamente | Aproximadamente igual |
| `→` | Seta | Transforma em / resulta em |

---

## Acrônimos

| Acrônimo | Significado | Explicação |
|----------|-------------|------------|
| **RAG** | Retrieval Augmented Generation | Busca + Contexto + LLM |
| **LLM** | Large Language Model | Modelo de linguagem (GPT, Claude, etc.) |
| **ML** | Machine Learning | Aprendizado de máquina |
| **NLP** | Natural Language Processing | Processamento de linguagem natural |
| **SGNS** | Skip-Gram Negative Sampling | Variante do Word2Vec |
| **TF-IDF** | Term Frequency - Inverse Document Frequency | Ponderação estatística |
| **SGD** | Stochastic Gradient Descent | Descida de gradiente estocástica |
| **ANN** | Approximate Nearest Neighbors | Busca aproximada de vizinhos |
| **HNSW** | Hierarchical Navigable Small World | Algoritmo de indexação vetorial |

---

**Criado para facilitar o aprendizado de Vector Databases e RAG! 📚**
