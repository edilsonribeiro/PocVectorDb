# 🔧 EXEMPLOS PRÁTICOS - Como Modificar o Código

## 📋 ÍNDICE

1. [Adicionar novos documentos](#1-adicionar-novos-documentos)
2. [Ajustar parâmetros do Word2Vec](#2-ajustar-parâmetros-do-word2vec)
3. [Modificar chunking](#3-modificar-chunking)
4. [Integrar LLM real](#4-integrar-llm-real)
5. [Adicionar mais metadados](#5-adicionar-mais-metadados)
6. [Busca avançada](#6-busca-avançada)

---

## 1. ADICIONAR NOVOS DOCUMENTOS

### **Exemplo: Adicionar documento sobre Machine Learning**

```csharp
// EM: Program.cs (dentro do bloco else, após docC)

var docD = """
Machine Learning é um campo da inteligência artificial que permite 
sistemas aprenderem e melhorarem a partir de dados sem serem 
explicitamente programados. Algoritmos de ML incluem regressão linear, 
árvores de decisão, redes neurais e deep learning.
""";

// Adicionar à lista de treinamento
var trainingTexts = new List<string> { docA, docB, docC, docD };

// Treinar Word2Vec com 4 documentos
word2vec.BuildVocabulary(trainingTexts);
word2vec.Train(trainingTexts, epochs: 5);

// Adicionar ao banco
store.AddDocument("docD", "Introdução a Machine Learning", docD,
    new() { ["category"] = "ai", ["lang"] = "pt", ["level"] = "iniciante" });
```

### **Exemplo: Carregar documentos de arquivos**

```csharp
// Criar pasta "docs" e adicionar arquivos .txt

var docFiles = Directory.GetFiles("docs", "*.txt");
var trainingTexts = new List<string>();

foreach (var file in docFiles)
{
    var content = File.ReadAllText(file, Encoding.UTF8);
    trainingTexts.Add(content);
}

// Treinar com todos os documentos
word2vec.BuildVocabulary(trainingTexts);
word2vec.Train(trainingTexts, epochs: 5);

// Adicionar ao banco
int docIndex = 0;
foreach (var file in docFiles)
{
    var content = File.ReadAllText(file, Encoding.UTF8);
    var fileName = Path.GetFileNameWithoutExtension(file);
    
    store.AddDocument($"doc{docIndex}", fileName, content,
        new() { ["category"] = "imported", ["source"] = file });
    
    docIndex++;
}
```

---

## 2. AJUSTAR PARÂMETROS DO WORD2VEC

### **Exemplo: Embeddings maiores (mais expressivos)**

```csharp
// ANTES:
const int WORD2VEC_DIM = 100;

// DEPOIS (mais expressivo, mas mais lento):
const int WORD2VEC_DIM = 200;

var word2vec = new Word2VecModel(
    embeddingDim: WORD2VEC_DIM,
    minCount: 2,
    windowSize: 5,
    negativeSamples: 15,
    learningRate: 0.025f
);
```

**Quando usar:**
- ✅ Dataset grande (1000+ documentos)
- ✅ Vocabulário complexo
- ❌ Pouco tempo de processamento

---

### **Exemplo: Vocabulário maior (incluir palavras raras)**

```csharp
// ANTES:
minCount: 2  // Ignora palavras com freq < 2

// DEPOIS:
minCount: 1  // Inclui TODAS as palavras (mesmo raras)

var word2vec = new Word2VecModel(
    embeddingDim: 100,
    minCount: 1,      // ← MUDANÇA AQUI
    windowSize: 5,
    negativeSamples: 15,
    learningRate: 0.025f
);
```

**Quando usar:**
- ✅ Vocabulário técnico específico
- ✅ Nomes próprios importantes
- ❌ Pode incluir typos/ruído

---

### **Exemplo: Janela maior (relações distantes)**

```csharp
// ANTES:
windowSize: 5  // Contexto de ±5 palavras

// DEPOIS:
windowSize: 10  // Contexto de ±10 palavras (relações mais distantes)

var word2vec = new Word2VecModel(
    embeddingDim: 100,
    minCount: 2,
    windowSize: 10,   // ← MUDANÇA AQUI
    negativeSamples: 15,
    learningRate: 0.025f
);
```

**Quando usar:**
- ✅ Documentos com frases longas
- ✅ Relações semânticas distantes
- ❌ Pode perder foco (muito contexto)

---

### **Exemplo: Mais epochs (treinamento mais longo)**

```csharp
// ANTES:
word2vec.Train(trainingTexts, epochs: 5);

// DEPOIS:
word2vec.Train(trainingTexts, epochs: 10);  // 2x mais tempo, melhor qualidade
```

**Quando usar:**
- ✅ Modelo não está aprendendo bem
- ✅ Tem tempo disponível
- ❌ Risco de overfitting em datasets pequenos

---

## 3. MODIFICAR CHUNKING

### **Exemplo: Chunks maiores (mais contexto)**

```csharp
// EM: VectorStore class

// ANTES:
const int CHUNK_MAX_CHARS = 220;
const int CHUNK_OVERLAP_CHARS = 60;

// DEPOIS:
const int CHUNK_MAX_CHARS = 500;      // Chunks maiores
const int CHUNK_OVERLAP_CHARS = 100;  // Mais sobreposição
```

**Efeito:**
- ✅ Mais contexto por chunk
- ✅ Menos chunks totais (mais rápido)
- ❌ Busca menos precisa (mais ruído)
- ❌ Mais custo de tokens (LLM)

---

### **Exemplo: Chunking por frases (semantic chunking)**

```csharp
// EM: VectorStore class

private static List<string> ChunkTextBySentences(string text, int maxSentences)
{
    // Dividir por frases (simples: por ponto final)
    var sentences = text.Split(new[] { '.', '!', '?' }, 
        StringSplitOptions.RemoveEmptyEntries);
    
    var chunks = new List<string>();
    var currentChunk = new StringBuilder();
    int sentenceCount = 0;
    
    foreach (var sentence in sentences)
    {
        currentChunk.Append(sentence.Trim());
        currentChunk.Append(". ");
        sentenceCount++;
        
        if (sentenceCount >= maxSentences)
        {
            chunks.Add(currentChunk.ToString().Trim());
            currentChunk.Clear();
            sentenceCount = 0;
        }
    }
    
    if (currentChunk.Length > 0)
        chunks.Add(currentChunk.ToString().Trim());
    
    return chunks;
}

// Usar:
var chunks = ChunkTextBySentences(content, maxSentences: 3);
```

---

## 4. INTEGRAR LLM REAL

### **Exemplo: OpenAI GPT-4**

```csharp
// 1. Instalar NuGet package:
// dotnet add package Azure.AI.OpenAI

using Azure.AI.OpenAI;

// 2. Modificar AskWithRag()

void AskWithRag(string question, Dictionary<string, string>? filter)
{
    // ... (código de busca existente) ...
    
    var retrieved = store.Search(question, TOP_CHUNKS, filter);
    var ctx = Rag.BuildContext(retrieved, MAX_CONTEXT_CHARS);
    
    // ═══════════════════════════════════════════════════════════════
    // INTEGRAÇÃO COM OPENAI GPT-4
    // ═══════════════════════════════════════════════════════════════
    
    var apiKey = Environment.GetEnvironmentVariable("OPENAI_API_KEY");
    var client = new OpenAIClient(apiKey);
    
    var messages = new[]
    {
        new ChatMessage(ChatRole.System, 
            "Você é um assistente que responde perguntas com base no contexto fornecido."),
        new ChatMessage(ChatRole.User, 
            $"Pergunta: {question}\n\nContexto:\n{ctx.ContextText}\n\nResponda com base no contexto.")
    };
    
    var response = await client.GetChatCompletionsAsync(
        "gpt-4",
        new ChatCompletionsOptions
        {
            Messages = { messages },
            Temperature = 0.7f,
            MaxTokens = 500
        }
    );
    
    Console.WriteLine("\n--- RESPOSTA DO GPT-4 ---");
    Console.WriteLine(response.Value.Choices[0].Message.Content);
    
    // Mostrar citações
    Console.WriteLine("\n--- CITACOES ---");
    foreach (var c in ctx.Citations)
        Console.WriteLine($"- {c}");
}
```

---

### **Exemplo: Ollama (LLM local)**

```csharp
// 1. Instalar Ollama: https://ollama.ai
// 2. Rodar modelo: ollama pull llama2

using System.Net.Http;

void AskWithRag(string question, Dictionary<string, string>? filter)
{
    // ... (código de busca) ...
    
    var ctx = Rag.BuildContext(retrieved, MAX_CONTEXT_CHARS);
    
    // ═══════════════════════════════════════════════════════════════
    // INTEGRAÇÃO COM OLLAMA (LOCAL)
    // ═══════════════════════════════════════════════════════════════
    
    using var httpClient = new HttpClient();
    
    var payload = new
    {
        model = "llama2",
        prompt = $"Pergunta: {question}\n\nContexto:\n{ctx.ContextText}\n\nResponda:",
        stream = false
    };
    
    var response = await httpClient.PostAsJsonAsync(
        "http://localhost:11434/api/generate",
        payload
    );
    
    var result = await response.Content.ReadFromJsonAsync<OllamaResponse>();
    
    Console.WriteLine("\n--- RESPOSTA DO LLAMA2 ---");
    Console.WriteLine(result.response);
}

record OllamaResponse(string response);
```

---

## 5. ADICIONAR MAIS METADADOS

### **Exemplo: Metadados de data e autor**

```csharp
store.AddDocument("docE", "Guia de Python", content,
    new()
    {
        ["category"] = "programming",
        ["lang"] = "pt",
        ["author"] = "João Silva",
        ["date"] = DateTime.Now.ToString("yyyy-MM-dd"),
        ["version"] = "1.0",
        ["tags"] = "python,tutorial,iniciante"
    }
);
```

### **Exemplo: Busca com múltiplos filtros**

```csharp
// Buscar apenas docs recentes de programação

var filter = new Dictionary<string, string>
{
    ["category"] = "programming",
    ["lang"] = "pt"
};

var results = store.Search("Como usar loops?", TOP_CHUNKS, filter);
```

---

## 6. BUSCA AVANÇADA

### **Exemplo: Busca com score mínimo**

```csharp
// EM: VectorStore.Search()

public List<SearchResult> SearchWithMinScore(
    string query, 
    int topK, 
    float minScore,
    Dictionary<string, string>? filter)
{
    var qv = Embed(query, _dim);
    
    IEnumerable<Chunk> candidates = _chunks;
    
    if (filter is not null && filter.Count > 0)
        candidates = candidates.Where(c => MatchesAll(c.Metadata, filter));
    
    return candidates
        .Select(c => new SearchResult(c.Id, c.Text, Cosine(qv, c.Vector), c.Metadata))
        .Where(r => r.Score >= minScore)  // ← FILTRO POR SCORE
        .OrderByDescending(x => x.Score)
        .Take(topK)
        .ToList();
}

// Usar:
var results = store.SearchWithMinScore(
    "Como funciona RAG?",
    topK: 10,
    minScore: 0.5f,  // Apenas resultados com score >= 0.5
    filter: new() { ["category"] = "ai" }
);
```

---

### **Exemplo: Re-ranking com diversidade**

```csharp
// EM: Rag class

public static List<SearchResult> DiversifyResults(
    List<SearchResult> results, 
    int topK)
{
    var diversified = new List<SearchResult>();
    var usedDocs = new HashSet<string>();
    
    // 1. Adicionar melhor resultado
    var best = results.OrderByDescending(r => r.Score).First();
    diversified.Add(best);
    usedDocs.Add(best.Metadata["docId"]);
    
    // 2. Adicionar resultados de documentos diferentes
    foreach (var result in results.OrderByDescending(r => r.Score))
    {
        if (diversified.Count >= topK)
            break;
        
        var docId = result.Metadata["docId"];
        
        if (!usedDocs.Contains(docId))
        {
            diversified.Add(result);
            usedDocs.Add(docId);
        }
    }
    
    // 3. Preencher com resultados do mesmo doc se necessário
    foreach (var result in results.OrderByDescending(r => r.Score))
    {
        if (diversified.Count >= topK)
            break;
        
        if (!diversified.Contains(result))
            diversified.Add(result);
    }
    
    return diversified;
}

// Usar:
var retrieved = store.Search(question, TOP_CHUNKS * 2, filter);
var diversified = Rag.DiversifyResults(retrieved, TOP_CHUNKS);
```

---

### **Exemplo: Busca híbrida (keyword + semantic)**

```csharp
// EM: VectorStore class

public List<SearchResult> HybridSearch(
    string query,
    int topK,
    Dictionary<string, string>? filter,
    float semanticWeight = 0.7f)  // 70% semantic, 30% keyword
{
    // 1. Busca semântica (cosine)
    var qv = Embed(query, _dim);
    
    // 2. Keywords da query
    var keywords = Tokenize(query).ToHashSet();
    
    IEnumerable<Chunk> candidates = _chunks;
    
    if (filter is not null && filter.Count > 0)
        candidates = candidates.Where(c => MatchesAll(c.Metadata, filter));
    
    return candidates
        .Select(c =>
        {
            // Score semântico
            float semanticScore = Cosine(qv, c.Vector);
            
            // Score keyword (quantas keywords aparecem no chunk)
            var chunkWords = Tokenize(c.Text).ToHashSet();
            float keywordScore = keywords.Count(k => chunkWords.Contains(k)) / 
                                 (float)keywords.Count;
            
            // Score híbrido
            float hybridScore = (semanticWeight * semanticScore) + 
                               ((1 - semanticWeight) * keywordScore);
            
            return new SearchResult(c.Id, c.Text, hybridScore, c.Metadata);
        })
        .OrderByDescending(x => x.Score)
        .Take(topK)
        .ToList();
}
```

---

## 💾 SALVAR E CARREGAR MODELO WORD2VEC

### **Exemplo: Persistir modelo treinado**

```csharp
// EM: Word2VecModel class

public void SaveModel(string path)
{
    var modelData = new
    {
        EmbeddingDim,
        VocabSize,
        Word2Id = word2id,
        Id2Word = id2word,
        W_in = W_in
    };
    
    var json = JsonSerializer.Serialize(modelData, new JsonSerializerOptions 
    { 
        WriteIndented = true 
    });
    
    File.WriteAllText(path, json, Encoding.UTF8);
    Console.WriteLine($"Modelo salvo em: {path}");
}

public void LoadModel(string path)
{
    var json = File.ReadAllText(path, Encoding.UTF8);
    var modelData = JsonSerializer.Deserialize<ModelData>(json);
    
    this.EmbeddingDim = modelData.EmbeddingDim;
    this.VocabSize = modelData.VocabSize;
    this.word2id = modelData.Word2Id;
    this.id2word = modelData.Id2Word;
    this.W_in = modelData.W_in;
    
    Console.WriteLine($"Modelo carregado de: {path}");
}

record ModelData(
    int EmbeddingDim,
    int VocabSize,
    Dictionary<string, int> Word2Id,
    Dictionary<int, string> Id2Word,
    float[][] W_in
);
```

### **Usar:**

```csharp
// Salvar após treinar
word2vec.Train(trainingTexts, epochs: 5);
word2vec.SaveModel("word2vec_model.json");

// Carregar em execuções futuras
if (File.Exists("word2vec_model.json"))
{
    word2vec.LoadModel("word2vec_model.json");
}
else
{
    word2vec.BuildVocabulary(trainingTexts);
    word2vec.Train(trainingTexts, epochs: 5);
    word2vec.SaveModel("word2vec_model.json");
}
```

---

## 🎯 EXEMPLOS DE TESTES

### **Testar similaridade de palavras**

```csharp
// Após treinar Word2Vec:

var similares = word2vec.GetMostSimilarWords("banco", topK: 10);

Console.WriteLine("\nPalavras mais similares a 'banco':");
foreach (var (word, similarity) in similares)
{
    Console.WriteLine($"  {word}: {similarity:F4}");
}

// Esperado (se corpus tiver conteúdo relacionado):
// database: 0.8523
// dados: 0.7821
// postgresql: 0.7234
// ...
```

---

### **Validar chunking**

```csharp
// Testar diferentes tamanhos de chunk:

var testText = "Lorem ipsum..."; // Texto longo

foreach (var chunkSize in new[] { 100, 220, 500 })
{
    var chunks = ChunkText(testText, chunkSize, overlap: chunkSize / 3);
    Console.WriteLine($"ChunkSize={chunkSize}: {chunks.Count} chunks gerados");
}
```

---

**Desenvolvido para facilitar modificações e experimentos! 🔧**
