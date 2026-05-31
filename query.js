import readlineSync from "readline-sync";
import { OllamaEmbeddings } from "@langchain/ollama";
import { Pinecone } from "@pinecone-database/pinecone";
import Groq from "groq-sdk";
import * as dotenv from "dotenv";

dotenv.config();

const groq = new Groq({
  apiKey: process.env.GROQ_API_KEY,
});

// minimal memory for follow-up questions
const history = [];

// rewrite follow-up questions
async function rewriteQuery(question) {
  if (history.length === 0) return question;

  const historyText = history
    .slice(-4)
    .map(h => `${h.role}: ${h.content}`)
    .join("\n");

  const response = await groq.chat.completions.create({
    model: "llama-3.1-8b-instant",
    temperature: 0,
    messages: [
      {
        role: "system",
        content: `
Rewrite the follow-up question into a standalone question.

Rules:
- Keep it short
- Preserve meaning
- Output ONLY the rewritten question
- Do not over complicate it
- Make sure while adding recent with history, it should make sense
`
      },
      {
        role: "user",
        content: `
History:
${historyText}

Question:
${question}
`
      }
    ]
  });

  return response.choices[0].message.content.trim();
}

async function chatting(question) {

  // rewrite query
  const rewrittenQuery = await rewriteQuery(question);
  console.log("\nRewritten:", rewrittenQuery);

  // embeddings
  const embeddings = new OllamaEmbeddings({
    model: "nomic-embed-text",
  });

  const queryVector = await embeddings.embedQuery(rewrittenQuery);

  // pinecone
  const pinecone = new Pinecone({
    apiKey: process.env.PINECONE_API_KEY,
  });

  const index = pinecone.Index(process.env.PINECONE_INDEX_NAME);

  const results = await index.query({
    topK: 30,
    vector: queryVector,
    includeMetadata: true,
  });

//   console.log("\n--- DEBUG ---");
//         results.matches.forEach((m, i) => {
//         const text = (m.metadata?.text || "").toLowerCase();

//         if (text.includes("merge sort")) {
//             console.log(`FOUND at index ${i}`);
//         }
//     });

  let matches = results.matches || [];

  if (matches.length === 0) {
    console.log("\nAnswer:\n");
    console.log("I could not find the answer in the provided document.");
    return;
  }

  // keyword + vector hybrid
  const queryWords = rewrittenQuery
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, "")
    .split(" ")
    .filter(w => w.length > 2);

  const keywordMatches = matches.filter(m => {
    const text = (m.metadata?.text || "").toLowerCase();
    return queryWords.some(word => text.includes(word));
  });

  const finalMatches = keywordMatches.length > 0 ? keywordMatches : matches;

  // build context
  const context = finalMatches
    .slice(0, 10)
    .map(m => m.metadata.text)
    .join("\n\n");

    // console.log("\n--- CONTEXT SENT TO LLM ---\n");
    // console.log(context.slice(0, 1000));

  if (!context || context.length < 50) {
    console.log("\nAnswer:\n");
    console.log("I could not find the answer in the provided document.");
    return;
  }

  // LLM (grounded)
  const response = await groq.chat.completions.create({
    model: "llama-3.1-8b-instant",
    temperature: 0,
    messages: [
      {
        role: "system",
        content: `
You are a document-grounded assistant.

Rules:
- Answer ONLY using the provided context
- Do NOT use external knowledge
- If relevant information exists, answer using it clearly
- If nothing relevant exists, respond EXACTLY:
"I could not find the answer in the provided document."

Context:
${context}
`
      },
      {
        role: "user",
        content: question,
      },
    ],
  });

  const answer = response.choices[0].message.content.trim();

  console.log("\nAnswer:\n");
  console.log(answer);

  // update memory
  history.push({ role: "user", content: question });
  history.push({ role: "assistant", content: answer });
}

async function main() {
  while (true) {
    const q = readlineSync.question("Ask --> ");
    await chatting(q);
  }
}

main();