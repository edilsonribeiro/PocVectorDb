# 🚀 GUIA RÁPIDO - VectorPocMinimal

## 📋 ÍNDICE

1. [O que cada arquivo faz](#o-que-cada-arquivo-faz)
2. [Fluxo de execução](#fluxo-de-execução)
3. [Principais conceitos](#principais-conceitos)
4. [Parâmetros ajustáveis](#parâmetros-ajustáveis)
5. [Troubleshooting](#troubleshooting)

---

## 📁 O QUE CADA ARQUIVO FAZ

### **Word2VecModel.cs** - Cérebro do Sistema
```
┌─────────────────────────────────────────┐
│      WORD2VEC MODEL                     │
├─────────────────────────────────────────┤
│                                         │
│  📚 BuildVocabulary()                   │
│     └─> Conta palavras, cria mapping    │
│                                         │
│  🎓 Train()                             │
│     └─> Aprende embeddings (ML)         │
│                                         │
│  📊 GetWordVector()                     │
│     └─> Retorna vetor de uma palavra    │
│                                         │
│  🔤 EmbedText()                         │
│     └─> Converte texto em vetor         │
│                                         │
│  🔍 GetMostSimilarWords()               │
│     └─> Encontra palavras similares     │
│                                         │
└─────────────────────────────────────────┘
```

**O que ele faz:** Implementa Word2Vec (Skip-gram + Negative Sampling) para aprender embeddings semânticos de palavras.

**Entrada:** Lista de textos  
**Saída:** Modelo treinado que converte palavras/textos em vetores

---

### **Program.cs** - Aplicação Principal
```
┌─────────────────────────────────────────┐
│         PROGRAM (MAIN)                  │
├─────────────────────────────────────────┤
│                                         │
│  1️⃣ Treina Word2Vec                     │
│                                         │
│  2️⃣ Cria VectorStore                    │
│                                         │
│  3️⃣ Adiciona documentos                 │
│     └─> Chunking + Embedding            │
│                                         │
│  4️⃣ Salva em JSON                       │
│                                         │
│  5️⃣ Faz perguntas (RAG Demo)            │
│     └─> Search → Context → Answer       │
│                                         │
└─────────────────────────────────────────┘
```

**O que ele faz:** Orquestra todo o sistema RAG (treina modelo, cria banco, faz buscas)

**Entrada:** 3 documentos de exemplo  
**Saída:** Respostas baseadas em busca semântica

---

### **VectorStore (classe dentro de Program.cs)** - Banco Vetorial
```
┌─────────────────────────────────────────┐
│         VECTOR STORE                    │
├─────────────────────────────────────────┤
│                                         │
│  📄 AddDocument()                       │
│     └─> Chunk + Embed + Store           │
│                                         │
│  🔎 Search()                            │
│     └─> Busca por similaridade          │
│                                         │
│  💾 Save() / Load()                     │
│     └─> Persistência JSON               │
│                                         │
│  ✂️  ChunkText()                        │
│     └─> Divide documento                │
│                                         │
│  📊 Embed()                             │
│     └─> Vetoriza texto                  │
│                                         │
└─────────────────────────────────────────┘
```

**O que ele faz:** Armazena chunks vetorizados e faz busca por similaridade

**Entrada:** Documentos completos  
**Saída:** Chunks mais similares à pergunta

---

### **store_chunks.json** - Banco Persistido
```json
[
  {
    "Id": "docA:0",
    "Text": "Qdrant é um banco vetorial...",
    "Vector": [0.12, -0.34, 0.56, ...],
    "Metadata": {
      "docId": "docA",
      "title": "Guia de RAG",
      "category": "ai",
      "chunkIndex": "0"
    }
  }
]
```

**O que ele faz:** Armazena todos os chunks (texto + vetor + metadados) em JSON

**Vantagem:** Não precisa treinar Word2Vec novamente (carrega em 0.1s!)

---

## 🔄 FLUXO DE EXECUÇÃO

### **Primeira Execução (~15 segundos)**
```
START
  │
  ├─> ❌ store_chunks.json não existe
  │
  ├─> 🤖 Treinar Word2Vec
  │    └─> BuildVocabulary() [0.5s]
  │    └─> Train() [10s]
  │
  ├─> 📝 Adicionar documentos
  │    └─> ChunkText() [0.5s]
  │    └─> EmbedText() [1s]
  │
  ├─> 💾 Salvar store_chunks.json [0.5s]
  │
  └─> 🎯 Fazer perguntas RAG [2s]
```

### **Execuções Seguintes (~2 segundos)**
```
START
  │
  ├─> ✅ store_chunks.json existe!
  │
  ├─> ⚡ Carregar JSON [0.1s]
  │
  └─> 🎯 Fazer perguntas RAG [2s]
```

---

## 💡 PRINCIPAIS CONCEITOS

### **1. EMBEDDING (Vetorização)**
```
TEXTO:    "banco de dados"
   ↓
TOKENIZE: ["banco", "de", "dados"]
   ↓
WORD2VEC: [
            [0.8, 0.3, -0.5, ...],  // "banco"
            [0.1, -0.2, 0.4, ...],  // "de"
            [0.7, 0.4, -0.3, ...]   // "dados"
          ]
   ↓
MÉDIA:    [0.53, 0.17, -0.13, ...]
   ↓
NORMALIZAR: [0.52, 0.16, -0.12, ...]  ← VETOR FINAL!
```

**Por quê?** Computadores não entendem texto, mas entendem números!

---

### **2. CHUNKING (Divisão)**
```
DOCUMENTO (500 chars):
"Qdrant é um banco vetorial usado para busca por 
similaridade. Em sistemas de RAG, você transforma..."

         ↓ CHUNK (220 chars, overlap 60)

┌─────────────────────────────┐
│ CHUNK 0:                    │
│ "Qdrant é um banco vetorial │
│  usado para busca por       │
│  similaridade. Em..."       │
└─────────────────────────────┘
         ↓ overlap 60 chars
┌─────────────────────────────┐
│ CHUNK 1:                    │
│ "similaridade. Em sistemas  │
│  de RAG, você transforma    │
│  documentos em..."          │
└─────────────────────────────┘
```

**Por quê?**
- ✅ Busca mais precisa (só a parte relevante)
- ✅ Economiza tokens do LLM (menos custo)
- ✅ Melhor foco (menos ruído)

---

### **3. SIMILARIDADE DO COSSENO**
```
PERGUNTA: "Como funciona RAG?"
VETOR:    [0.8, 0.6, 0.1]

CHUNK A (sobre RAG):
VETOR:    [0.7, 0.5, 0.2]
COSINE:   0.95  ← MUITO SIMILAR! ⭐⭐⭐

CHUNK B (sobre pão):
VETOR:    [-0.3, 0.2, 0.9]
COSINE:   0.12  ← POUCO SIMILAR ⭐
```

**Fórmula:**
```
cosine(A, B) = (A · B) / (||A|| × ||B||)

Com normalização: cosine(A, B) = A · B
```

**Interpretação:**
- `1.0` → Idênticos
- `0.8` → Muito similares
- `0.0` → Sem relação
- `-1.0` → Opostos

---

### **4. RAG (Retrieval Augmented Generation)**
```
┌──────────────────────────────────────┐
│          FLUXO RAG                   │
├──────────────────────────────────────┤
│                                      │
│  PERGUNTA: "Como funciona RAG?"      │
│      ↓                               │
│  RETRIEVE: Busca chunks similares    │
│      ↓                               │
│  AUGMENT: Monta contexto             │
│      ↓                               │
│  [GENERATE]: LLM responde            │
│                                      │
└──────────────────────────────────────┘
```

**Vantagens vs LLM puro:**
- ✅ Dados atualizados (não limitado ao treino)
- ✅ Informação privada (docs da empresa)
- ✅ Rastreabilidade (citações verificáveis)
- ✅ Menos alucinação (baseado em fatos)

---

## ⚙️ PARÂMETROS AJUSTÁVEIS

### **Word2Vec**
| Parâmetro | Valor Atual | O que faz | Como ajustar |
|-----------|-------------|-----------|--------------|
| `embeddingDim` | 100 | Tamanho do vetor | ↑ Mais expressivo (200-300)<br>↓ Mais rápido (50) |
| `minCount` | 2 | Frequência mínima | ↑ Menos palavras (5)<br>↓ Mais palavras (1) |
| `windowSize` | 5 | Janela de contexto | ↑ Relações distantes (10)<br>↓ Só palavras próximas (2) |
| `negativeSamples` | 15 | Amostras negativas | ↑ Mais preciso, mais lento (20)<br>↓ Mais rápido (5) |
| `learningRate` | 0.025 | Taxa de aprendizado | ↑ Rápido, instável (0.1)<br>↓ Lento, estável (0.01) |

### **Chunking**
| Parâmetro | Valor Atual | O que faz | Como ajustar |
|-----------|-------------|-----------|--------------|
| `CHUNK_MAX_CHARS` | 220 | Tamanho do chunk | ↑ Mais contexto, mais ruído (500)<br>↓ Menos contexto, mais preciso (100) |
| `CHUNK_OVERLAP_CHARS` | 60 | Sobreposição | ↑ Menos perda de info (100)<br>↓ Menos redundância (20) |

### **RAG**
| Parâmetro | Valor Atual | O que faz | Como ajustar |
|-----------|-------------|-----------|--------------|
| `TOP_CHUNKS` | 6 | Chunks retornados | ↑ Mais contexto (10)<br>↓ Mais focado (3) |
| `MAX_CONTEXT_CHARS` | 900 | Limite de contexto | ↑ Mais info, mais custo (2000)<br>↓ Mais focado, mais barato (500) |

---

## 🔧 TROUBLESHOOTING

### **Erro: "Vocabulário vazio"**
```
[Word2Vec] AVISO: Nenhum par gerado! Vocabulário vazio?
```

**Causa:** Textos muito curtos ou minCount muito alto  
**Solução:** Diminuir `minCount` de 2 para 1

---

### **Erro: "Vetor inválido"**
```
Chunk docA:0: vetor inválido (esperado DIM=100, veio 0)
```

**Causa:** Word2Vec não foi treinado antes de adicionar documentos  
**Solução:** Sempre chamar `BuildVocabulary()` e `Train()` ANTES de `AddDocument()`

---

### **Busca retorna chunks irrelevantes**
```
Pergunta sobre RAG → retorna chunks sobre pão de queijo
```

**Causa:** Modelo não está treinado ou vocabulário insuficiente  
**Solução:**
1. Adicionar mais documentos de treinamento
2. Aumentar `epochs` de 5 para 10
3. Usar filtros de metadados (`category=ai`)

---

### **Primeira execução muito lenta**
```
Treinamento demora 30+ segundos
```

**Causa:** Normal em datasets grandes  
**Solução:**
1. Reduzir `epochs` de 5 para 3
2. Reduzir `embeddingDim` de 100 para 50
3. Próximas execuções serão rápidas (carrega JSON)

---

### **JSON muito grande**
```
store_chunks.json com 50+ MB
```

**Causa:** Muitos documentos ou chunks grandes  
**Solução:**
1. Reduzir `CHUNK_MAX_CHARS` de 220 para 150
2. Aumentar `CHUNK_OVERLAP_CHARS` para evitar chunks duplicados
3. Em produção: usar banco vetorial real (Qdrant, Pinecone)

---

## 📊 BENCHMARKS TÍPICOS

| Operação | Tempo (primeira vez) | Tempo (carregado) |
|----------|---------------------|-------------------|
| BuildVocabulary | 0.5s | - |
| Train (5 epochs) | 10s | - |
| ChunkText (3 docs) | 0.5s | - |
| EmbedText (9 chunks) | 1s | - |
| Save JSON | 0.5s | - |
| **TOTAL (criar)** | **~15s** | - |
| Load JSON | - | 0.1s |
| Search (1 pergunta) | 0.3s | 0.3s |
| **TOTAL (carregar)** | - | **~2s** |

---

## 🎓 PRÓXIMOS PASSOS

### **Nível Iniciante**
- [ ] Adicionar mais documentos
- [ ] Testar diferentes perguntas
- [ ] Ajustar parâmetros e ver o impacto

### **Nível Intermediário**
- [ ] Integrar com LLM real (OpenAI, Claude)
- [ ] Adicionar mais categorias de documentos
- [ ] Implementar semantic chunking

### **Nível Avançado**
- [ ] Migrar para banco vetorial real (Qdrant, Pinecone)
- [ ] Usar embeddings melhores (BERT, OpenAI)
- [ ] Implementar re-ranking
- [ ] Adicionar índice HNSW para escalabilidade

---

## 📚 REFERÊNCIAS RÁPIDAS

**Papers:**
- [Word2Vec (Mikolov et al., 2013)](https://arxiv.org/abs/1301.3781)
- [Negative Sampling (Mikolov et al., 2013)](https://arxiv.org/abs/1310.4546)

**Bancos Vetoriais:**
- [Qdrant](https://qdrant.tech/)
- [Pinecone](https://www.pinecone.io/)
- [Weaviate](https://weaviate.io/)

**Embeddings:**
- [Sentence Transformers](https://www.sbert.net/)
- [OpenAI Embeddings](https://platform.openai.com/docs/guides/embeddings)

---

**Desenvolvido com 💙 para aprendizado de IA e Vector Databases**
