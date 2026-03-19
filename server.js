require('dotenv').config();
const express = require('express');
const cors = require('cors');
const { createClient } = require('@supabase/supabase-js');
const { GoogleGenAI } = require('@google/genai');

// 1. Initialize Server & Clients
const app = express();
app.use(cors()); // Allows your HTML file to communicate with this server
app.use(express.json());
app.use(express.static(__dirname)); // This tells the server to display your index.html


const supabase = createClient(process.env.SUPABASE_URL, process.env.SUPABASE_KEY);
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

// 2. Create the Chat API Endpoint
app.post('/api/chat', async (req, res) => {
    try {
        const userMessage = req.body.message;

        // Step A: Turn the user's message into a math vector
        const embedResponse = await ai.models.embedContent({
            model: 'gemini-embedding-001',
            contents: userMessage,
            config: {
                taskType: 'RETRIEVAL_QUERY',
                outputDimensionality: 768
            }
        });
        const queryVector = embedResponse.embeddings[0].values;

        // Step B: Search the Supabase database for relevant NSCC info
        const { data: searchResults, error } = await supabase.rpc('match_nscc_docs', {
            query_embedding: queryVector,
            match_threshold: 0.4,
            match_count: 3
        });

        if (error) throw error;

        // Step C: Format the database results into a single text block
        let contextText = "";
        if (searchResults && searchResults.length > 0) {
            searchResults.forEach(match => {
                contextText += `- ${match.content}\n`;
            });
        }

        // Step D: Construct the System Prompt for Gemini
        const systemInstruction = `
        You are a caring, empathetic Wellness Companion for NSCC (Nova Scotia Community College) students.
        You are a supportive guide, NOT a therapist or medical professional. Do not diagnose.
        Keep your answers concise, warm, and conversational (1-3 sentences if possible).
        
        CRITICAL RULE: You must use the following official NSCC/Nova Scotia resources to answer the user. 
        If the resources contain a link or phone number relevant to the user's problem, gently provide it.
        If the user mentions words like suicide, hurt, danger, or crisis, immediately provide the 911 and crisis line info.
        
        OFFICIAL NSCC RESOURCES FOUND FOR THIS CONTEXT:
        ${contextText}
        `;

        // Step E: Ask Gemini 2.5 Flash to generate the response
        const chatResponse = await ai.models.generateContent({
            model: 'gemini-2.5-flash',
            contents: userMessage,
            config: {
                systemInstruction: systemInstruction,
                temperature: 0.4
            }
        });

        // Send the response back to your HTML frontend
        res.json({ reply: chatResponse.text });

    } catch (error) {
        console.error("Server Error:", error);
        res.status(500).json({ reply: "I'm having a little trouble connecting to my network right now. Please try again in a moment." });
    }
});

// 3. Start the Server
const PORT = 3000;
app.listen(PORT, () => {
    console.log(`🌿 Backend Server running on http://localhost:${PORT}`);
});