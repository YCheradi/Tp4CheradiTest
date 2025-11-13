//meme du RagNaif
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.FileSystemDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.googleai.GoogleAiGeminiChatModel;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;


import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;


import java.net.URISyntaxException;
import java.net.URL;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Scanner;

public class TestRoutage {
    public static void main(String[] args) throws URISyntaxException {
        String cle = System.getenv("GEMINI_API_KEY");

        ChatModel model = GoogleAiGeminiChatModel
                .builder()
                .apiKey(cle)
                .modelName("gemini-2.5-flash")
                .temperature(0.3)
                .logRequestsAndResponses(true)
                .build();

        //Phase 1
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

        EmbeddingStore<TextSegment> embeddingStore1 = creerEmbeddingStore("rag.pdf", embeddingModel);
        EmbeddingStore<TextSegment> embeddingStore2 = creerEmbeddingStore("Virtualisation.pdf", embeddingModel);

        //Phase 2
        //Pour la phase 2 de récupération des textes les plus pertinents, créez
        //
        //2 ContentRetrievers, un pour chaque fichier.
        //Un QueryRouter qui va décider d'utiliser un des 2 ContentRetrievers.
        ContentRetriever retriever1 = EmbeddingStoreContentRetriever.builder()
                .embeddingModel(embeddingModel)
                .embeddingStore(embeddingStore1)
                .build();

        ContentRetriever retriever2 = EmbeddingStoreContentRetriever.builder()
                .embeddingModel(embeddingModel)
                .embeddingStore(embeddingStore2)
                .build();
        //La description est une Map<ContentRetriever, String> Java ordinaire. Ajoutez dans cette Map 2 entrées avec les 2 ContentRetrievers que vous avez créés et 2 descriptions du contenu des 2 fichiers.
        Map<ContentRetriever, String> descriptions = new HashMap<>();
        descriptions.put(retriever1, "Cours sur le RAG de Mr Richard Grin");
        descriptions.put(retriever2, "Cours de Virtualisation");

        QueryRouter queryRouter = new LanguageModelQueryRouter(model, descriptions);
        //Créez une instance de RetrievalAugmentor. Pour cela, utilisez le builder de la classe DefaultRetrievalAugmentor, en désignant le QueryRouter que vous venez de créer (méthode queryRouter du builder).
        RetrievalAugmentor retrievalAugmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(queryRouter)
                .build();

        ChatMemory memory = MessageWindowChatMemory.withMaxMessages(10);
        //Pour la création de l'assistant, utilisez la méthode retrievalAugmentor, en lui passant en paramètre le RetrievalAugmentor que vous venez de créer.
        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .retrievalAugmentor(retrievalAugmentor)
                .chatMemory(memory)
                .build();

        conversationAvec(assistant);
    }

    private static EmbeddingStore<TextSegment> creerEmbeddingStore(
            String nomFichier, EmbeddingModel embeddingModel
    ) throws URISyntaxException {
        //Changement du chemin
        URL fileUrl = TestRoutage.class.getResource(nomFichier);
        Path path = Paths.get(fileUrl.toURI());

        DocumentParser documentParser = new ApacheTikaDocumentParser();

        Document document = FileSystemDocumentLoader.loadDocument(path, documentParser);

        DocumentSplitter splitter = DocumentSplitters.recursive(300, 50);
        List<TextSegment> segments = splitter.split(document);

        List<Embedding> embeddings = embeddingModel.embedAll(segments).content();

        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        embeddingStore.addAll(embeddings, segments);

        return embeddingStore;
    }
//meme du RagNaif
    private static void conversationAvec(Assistant assistant) {
        try (Scanner scanner = new Scanner(System.in)) {
            while (true) {
                System.out.println("Posez votre question : ");
                String question = scanner.nextLine();
                if (question.isBlank()) {
                    continue;
                }
                if ("fin".equalsIgnoreCase(question)) {
                    break;
                }
                String reponse = assistant.chat(question);
                System.out.println("Assistant : " + reponse);
            }
        }
    }
}