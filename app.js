const fs = require('fs');
const path = require('path');
const axios = require('axios');
const crypto = require('crypto');
const fg = require('fast-glob');
const Database = require('better-sqlite3');

class DatabaseManager {
    constructor(dbPath = 'database.sqlite') {
        this.db = new Database(dbPath);
        this.initializeDatabase();
    }

    initializeDatabase() {
        try {
            // Create the Images table with vector extension support
            this.db.exec(`
                CREATE TABLE IF NOT EXISTS Images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    hash TEXT NOT NULL UNIQUE,
                    imagePath TEXT NOT NULL,
                    description TEXT NOT NULL,
                    embeddings BLOB NOT NULL,
                    embeddingDimensions INTEGER NOT NULL,
                    model TEXT NOT NULL,
                    createdAt DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            `);

            this.db.exec(`CREATE INDEX IF NOT EXISTS idx_images_hash ON Images(hash)`);

            console.log('Database and tables initialized!');
        } catch (error) {
            console.error('Error initializing database:', error);
            throw error;
        }
    }

    prepareStatements() {
        this.insertImageStmt = this.db.prepare(`
            INSERT INTO Images (hash, imagePath, description, embeddings, embeddingDimensions, model)
            VALUES (?, ?, ?, ?, ?, ?)
        `);

        this.findByHashStmt = this.db.prepare(`
            SELECT * FROM Images WHERE hash = ?
        `);

        this.getAllImagesStmt = this.db.prepare(`
            SELECT id, hash, imagePath, description, embeddingDimensions, model, createdAt FROM Images
        `);

        this.getEmbeddingByIdStmt = this.db.prepare(`
            SELECT embeddings, embeddingDimensions FROM Images WHERE id = ?
        `);
    }

    insertImage(imageData) {
        if (!this.insertImageStmt) this.prepareStatements();

        const vector = new Float32Array(imageData.embeddings);

        return this.insertImageStmt.run(
            imageData.hash,
            imageData.imagePath,
            imageData.description,
            Buffer.from(vector.buffer),
            imageData.embeddingDimensions,
            imageData.model
        );
    }

    findImageByHash(hash) {
        if (!this.findByHashStmt) this.prepareStatements();
        return this.findByHashStmt.get(hash);
    }

    getAllImages() {
        if (!this.getAllImagesStmt) this.prepareStatements();
        return this.getAllImagesStmt.all();
    }

    getEmbeddingById(id) {
        if (!this.getEmbeddingByIdStmt) this.prepareStatements();
        const result = this.getEmbeddingByIdStmt.get(id);
        if (result) {
            result.embeddings = new Float32Array(result.embeddings.buffer);
        }
        return result;
    }

    findSimilarImages(queryEmbedding, limit = 5) {
        const images = this.getAllImages();
        const similarities = [];

        for (const image of images) {
            const embeddingData = this.getEmbeddingById(image.id);
            if (embeddingData) {
                const similarity = this.calculateCosineSimilarity(queryEmbedding, embeddingData.embeddings);
                similarities.push({
                    ...image,
                    similarity: similarity,
                    distance: 1 - similarity
                });
            }
        }

        return similarities
            .sort((a, b) => b.similarity - a.similarity)
            .slice(0, limit);
    }

    calculateCosineSimilarity(embedding1, embedding2) {
        if (embedding1.length !== embedding2.length) {
            throw new Error('Embeddings must have the same dimensions');
        }

        let dotProduct = 0;
        let norm1 = 0;
        let norm2 = 0;

        for (let i = 0; i < embedding1.length; i++) {
            dotProduct += embedding1[i] * embedding2[i];
            norm1 += embedding1[i] * embedding1[i];
            norm2 += embedding2[i] * embedding2[i];
        }

        return dotProduct / (Math.sqrt(norm1) * Math.sqrt(norm2));
    }

    close() {
        this.db.close();
    }
}

class MoondreamEmbeddings {
    constructor(ollamaUrl = 'http://localhost:11434', dbPath = 'database.sqlite') {
        this.ollamaUrl = ollamaUrl;
        this.modelName = 'moondream';
        this.db = new DatabaseManager(dbPath);
    }

    async getFilesByExtension(directory, extension) {
        const pattern = `${directory}/**/*.${extension}`;
        console.log(pattern)
        try {
            const files = await fg(pattern, { onlyFiles: true });
            return files;
        } catch (error) {
            console.error('Error finding files:', error);
            return [];
        }
    }

    async getFileSHA256(filePath) {
        return new Promise((resolve, reject) => {
            const hash = crypto.createHash('sha256');
            const stream = fs.createReadStream(filePath);

            stream.on('data', (data) => {
                hash.update(data);
            });

            stream.on('end', () => {
                resolve(hash.digest('hex'));
            });

            stream.on('error', (err) => {
                reject(err);
            });
        });
    }

    async checkOllamaStatus() {
        try {
            const response = await axios.get(`${this.ollamaUrl}/api/tags`);
            return response.status === 200;
        } catch (error) {
            throw new Error(`Ollama is not accessible at ${this.ollamaUrl}. Make sure Ollama is running.`);
        }
    }

    async checkModelAvailability() {
        try {
            const response = await axios.get(`${this.ollamaUrl}/api/tags`);
            const models = response.data.models || [];
            const moondreamModel = models.find(model =>
                model.name.includes('moondream') || model.name.includes(this.modelName)
            );

            if (!moondreamModel) {
                console.log('Available models:', models.map(m => m.name));
                throw new Error(`Moondream model not found. Please pull it first: ollama pull moondream`);
            }

            this.modelName = moondreamModel.name;
            console.log(`Using model: ${this.modelName}`);
            return true;
        } catch (error) {
            throw error;
        }
    }

    imageToBase64(imagePath) {
        try {
            if (!fs.existsSync(imagePath)) {
                throw new Error(`Image file not found: ${imagePath}`);
            }

            const imageBuffer = fs.readFileSync(imagePath);
            const base64Image = imageBuffer.toString('base64');
            const ext = path.extname(imagePath).toLowerCase();

            // Determine MIME type
            let mimeType;
            switch (ext) {
                case '.jpg':
                case '.jpeg':
                    mimeType = 'image/jpeg';
                    break;
                case '.png':
                    mimeType = 'image/png';
                    break;
                case '.gif':
                    mimeType = 'image/gif';
                    break;
                case '.webp':
                    mimeType = 'image/webp';
                    break;
                default:
                    mimeType = 'image/jpeg'; // default fallback
            }

            return {
                data: base64Image,
                mimeType: mimeType
            };
        } catch (error) {
            throw new Error(`Error reading image: ${error.message}`);
        }
    }

    async generateImageEmbeddings(imagePath, prompt = "Describe this image in detail.") {
        try {
            console.log('Checking Ollama status...');
            await this.checkOllamaStatus();

            console.log('Checking model availability...');
            await this.checkModelAvailability();

            console.log('Converting image to base64...');
            const imageData = this.imageToBase64(imagePath);

            console.log('Generating embeddings...');

            const descriptionResponse = await axios.post(`${this.ollamaUrl}/api/generate`, {
                model: this.modelName,
                prompt: prompt,
                images: [imageData.data],
                stream: false,
                options: {
                    temperature: 0.1,
                    top_p: 0.9
                }
            }, {
                timeout: 60000
            });

            const imageDescription = descriptionResponse.data.response;
            console.log('Image description:', imageDescription);

            // Generate embeddings from the description
            const embeddingResponse = await axios.post(`${this.ollamaUrl}/api/embeddings`, {
                model: this.modelName,
                prompt: imageDescription
            });

            return {
                imagePath: imagePath,
                description: imageDescription,
                embeddings: embeddingResponse.data.embedding,
                embeddingDimensions: embeddingResponse.data.embedding.length,
                model: this.modelName,
                timestamp: new Date().toISOString()
            };

        } catch (error) {
            if (error.response) {
                throw new Error(`Ollama API error: ${error.response.status} - ${error.response.data?.error || error.message}`);
            } else if (error.code === 'ECONNREFUSED') {
                throw new Error('Connection refused. Make sure Ollama is running on the specified port.');
            } else {
                throw new Error(`Error generating embeddings: ${error.message}`);
            }
        }
    }

    async processAndStoreImage(imagePath, prompt) {
        const hash = await this.getFileSHA256(imagePath);
        const existingImage = this.db.findImageByHash(hash);
        if (existingImage) {
            console.warn(`Image ${imagePath} already exists in database`);
            return existingImage;
        }

        const result = await this.generateImageEmbeddings(imagePath, prompt);
        result.hash = hash;

        const insertResult = this.db.insertImage(result);
        console.log(`Stored image ${imagePath} with ID: ${insertResult.lastInsertRowid}`);

        return result;
    }

    async searchSimilarImages(queryImagePath, limit = 5, prompt) {
        const queryResult = await this.generateImageEmbeddings(queryImagePath, prompt);
        return this.db.findSimilarImages(queryResult.embeddings, limit);
    }

    async processDirectory(directoryPath, extensions = ['jpg', 'jpeg', 'png', 'gif', 'webp']) {
        const allFiles = [];

        // Get all image files
        for (const ext of extensions) {
            const files = await this.getFilesByExtension(directoryPath, ext);
            allFiles.push(...files);
        }

        console.log(`Found ${allFiles.length} image files`);

        let successCount = 0;
        let failureCount = 0;

        for (const filePath of allFiles) {
            try {
                await this.processAndStoreImage(filePath);
                successCount++;
                console.log(`Processed ${successCount}/${allFiles.length} files, Failed: ${failureCount}`);
            } catch (error) {
                failureCount++;
                console.error(`Failed to process ${filePath}:`, error.message);
            }
        }

        console.log(`\nProcessing complete:`);
        console.log(`Successfully processed: ${successCount}`);
        console.log(`Failed: ${failureCount}`);
        console.log(`Total: ${allFiles.length}`);

        return { successCount, failureCount, total: allFiles.length };
    }

    calculateCosineSimilarity(embedding1, embedding2) {
        return this.db.calculateCosineSimilarity(embedding1, embedding2);
    }

    async saveEmbeddings(result, outputPath) {
        try {
            const jsonString = JSON.stringify(result, null, 2);
            fs.writeFileSync(outputPath, jsonString);
            console.log(`Embeddings saved to: ${outputPath}`);
        } catch (error) {
            throw new Error(`Error saving embeddings: ${error.message}`);
        }
    }

    async generateTextEmbeddings(prompt) {
        try {
            console.log('Checking Ollama status...');
            await this.checkOllamaStatus();

            console.log('Checking model availability...');
            await this.checkModelAvailability();

            console.log('Generating embeddings for prompt:', prompt);

            const embeddingResponse = await axios.post(`${this.ollamaUrl}/api/embeddings`, {
                model: this.modelName,
                prompt: prompt
            });

            return {
                prompt,
                embeddings: embeddingResponse.data.embedding,
                embeddingDimensions: embeddingResponse.data.embedding.length,
                model: this.modelName,
                timestamp: new Date().toISOString()
            };
        } catch (error) {
            if (error.response) {
                throw new Error(`Ollama API error: ${error.response.status} - ${error.response.data?.error || error.message}`);
            } else if (error.code === 'ECONNREFUSED') {
                throw new Error('Connection refused. Make sure Ollama is running on the specified port.');
            } else {
                throw new Error(`Error generating text embeddings: ${error.message}`);
            }
        }
    }

    async searchByPrompt(prompt, limit = 5) {
        const queryResult = await this.generateTextEmbeddings(prompt);
        return this.db.findSimilarImages(queryResult.embeddings, limit);
    }

    close() {
        this.db.close();
    }
}

async function main() {
    const embedder = new MoondreamEmbeddings();
    try {
        const results = await embedder.searchByPrompt("3 people", 5);
        results.forEach((img, idx) => {
            console.log(`${idx + 1}. ${img.imagePath} (Similarity: ${img.similarity.toFixed(4)})`);
        });

    } catch (error) {
        console.error('Error:', error.message);
    } finally {
        embedder.close();
    }
}

module.exports = { MoondreamEmbeddings, DatabaseManager };
if (require.main === module) {
    main();
}