import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { OllamaEmbeddings } from "@langchain/ollama";
import { Pinecone } from "@pinecone-database/pinecone";
import pdf from "pdf-parse";
import fs from "fs";
import * as dotenv from "dotenv";

dotenv.config();

async function indexDocument() {
  try {
    const dataBuffer = fs.readFileSync("./dsa.pdf");
    const pdfData = await pdf(dataBuffer);
    const rawText = pdfData.text;

    const docs = [
      {
        pageContent: rawText,
        metadata: {},
      },
    ];

    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: 1500,
      chunkOverlap: 300,
    });

    const splitDocs = await splitter.splitDocuments(docs);

    console.log("Chunks:", splitDocs.length);

    // LOCAL EMBEDDINGS
    const embeddings = new OllamaEmbeddings({
      model: "nomic-embed-text",
    });

    const pinecone = new Pinecone({
      apiKey: process.env.PINECONE_API_KEY,
    });

    const index = pinecone.Index(process.env.PINECONE_INDEX_NAME);

    const BATCH_SIZE = 20;

    for (let i = 0; i < splitDocs.length; i += BATCH_SIZE) {
      const batch = splitDocs.slice(i, i + BATCH_SIZE);
      const texts = batch.map(d => d.pageContent);

      const embeddingsBatch = await embeddings.embedDocuments(texts);

      const vectors = embeddingsBatch.map((emb, j) => ({
        id: `doc-${i + j}`,
        values: emb,
        metadata: {
          text: texts[j],
        },
      }));

      await index.upsert(vectors);

      console.log(`Uploaded ${i} → ${i + vectors.length}`);
    }

    console.log("Indexing complete");
  } catch (err) {
    console.error("Error:", err.message);
  }
}

indexDocument();