const express = require('express');
const path = require('path');
const { MoondreamEmbeddings } = require('./app.js');

const app = express();
const port = 3000;

app.use(express.json());
app.use(express.static('public'));

const embedder = new MoondreamEmbeddings();

// Index directory endpoint
app.post('/api/index', async (req, res) => {
    try {
        const { directoryPath } = req.body;
        if (!directoryPath) {
            return res.status(400).json({ error: 'Directory path is required' });
        }
        
        const result = await embedder.processDirectory(directoryPath);
        res.json({ success: true, result });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// Search similar images endpoint
app.post('/api/search/image', async (req, res) => {
    try {
        const { imagePath, limit = 5 } = req.body;
        if (!imagePath) {
            return res.status(400).json({ error: 'Image path is required' });
        }
        
        const results = await embedder.searchSimilarImages(imagePath, limit);
        res.json({ success: true, results });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// Search by prompt endpoint
app.post('/api/search/prompt', async (req, res) => {
    try {
        const { prompt, limit = 5 } = req.body;
        if (!prompt) {
            return res.status(400).json({ error: 'Prompt is required' });
        }
        
        const results = await embedder.searchByPrompt(prompt, limit);
        res.json({ success: true, results });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

app.listen(port, () => {
    console.log(`Server running at http://localhost:${port}`);
});

process.on('SIGINT', () => {
    embedder.close();
    process.exit();
});