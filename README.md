<h1>Data Analysis Project</h1>
<p>This project analyzes customer reviews from the Amazon <em>Cell Phones and Accessories</em> dataset. It provides a text-processing pipeline and uses topic-modeling techniques to identify recurring themes in the review text.</p>
<p>It uses <code>Cell_Phones_and_Accessories_5.json</code>, a collection of Amazon reviews for cell phones and accessories. The dataset is also available on <a href="https://www.kaggle.com/datasets/hakim11/cell-phones-and-accessories-5">Kaggle</a>.</p><h2>Project workflow</h2>
<ol>
  <li><strong>Preprocessing:</strong> extracts the review text and creates a cleaned version of each review.</li>
  <li><strong>Text embedding:</strong> creates Bag of Words and TF-IDF document-term representations.</li>
  <li><strong>Topic extraction:</strong> evaluates LDA and LSA topic models using the <code>c_v</code> coherence metric.</li>
</ol><h3>1. <code>preprocessing.ipynb</code></h3>
<p>This notebook reads the JSON-lines in the dataset, extracts the <code>reviewText</code> field from each record, and writes the original review text to <code>reviews_only.txt</code>.</p>
<p>It then applies the following preprocessing steps:</p>
<ul>
  <li>Convert text to lowercase and expands contractions.</li>
  <li>Remove non-alphabetic characters.</li>
  <li>Reduce sequences of three or more repeated letters.</li>
  <li>Correct spelling.</li>
  <li>Removes English stop words while retaining the negations <code>no</code>, <code>not</code>, and <code>nor</code>.</li>
  <li>Uses part-of-speech tagging and WordNet lemmatization.</li>
</ul>
<p>The cleaned reviews are saved to <code>cleaned_review.txt</code>.</p>
<p>During the first run the notebook downloads the required NLTK resources. An internet connection is therefore required the first time the notebook is run</p>
<h3>2. <code>text_embedding.ipynb</code></h3>
<p>This notebook reads <code>cleaned_review.txt</code> and builds two document-term matrices:</p>
<ul>
  <li><strong>Bag of Words (BoW)</strong>, using <code>CountVectorizer</code>.</li>
  <li><strong>TF-IDF</strong>, using <code>TfidfVectorizer</code>.</li>
</ul>
<p>Both vectorizers use unigrams and bigrams (<code>ngram_range=(1, 2)</code>), retain at most 50 features (<code>max_features=50</code>), and require a minimum document frequency of 100 (<code>min_df=100</code>). The resulting matrices are converted to Pandas DataFrames.</p><h3>3. <code>topics_extraction.ipynb</code></h3>
<p>This notebook reads <code>cleaned_review.txt</code> and creates its own text representations for topic modeling.</p>
<ul>
  <li><strong>Latent Dirichlet Allocation (LDA):</strong> uses TF-IDF features.</li>
  <li><strong>Latent Semantic Analysis (LSA):</strong> is implemented with TruncatedSVD and uses Bag of Words features.</li>
</ul>
<p>For both approaches, the custom vectorization configuration uses unigrams and bigrams, up to 5,000 features, and a minimum document frequency of 100. It computes the <code>c_v</code> topic coherence score, then displays the three highest-scoring configurations for each approach, with the 10 most representative terms for each topic.</p>
<h2>Installation</h2>
<h3>Prerequisites</h3>
<ul>
  <li>Python 3.11 or newer.</li>
  <li>Git and Git LFS.</li>
  <li>Jupyter Notebook.</li>
</ul>  
<p>
<p>The dataset file is managed with <a href="https://git-lfs.com/">Git Large File Storage (Git LFS)</a>. Install Git LFS using the instructions for your operating system at <a href="https://git-lfs.com/">git-lfs.com</a>. </p><h3>1. Clone the repository and download the dataset</h3><pre><code class="language-bash">git lfs install
git clone https://github.com/blindmonkeys/data_analysis.git
cd data_analysis
git lfs pull</code></pre><h3>2. Create and activate a virtual environment</h3>
<p><strong>Linux</strong></p><pre><code class="language-bash">python3 -m venv .venv
source .venv/bin/activate</code></pre><p><strong>macOS</strong></p><pre><code class="language-bash">python3 -m venv .venv
source .venv/bin/activate</code></pre><p><strong>Windows (PowerShell)</strong></p><pre><code class="language-powershell">py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1</code></pre><h3>3. Install the project dependencies and Jupyter Notebook</h3><pre><code class="language-bash">python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install notebook</code></pre><h2>Usage</h2>
<ol>
  <li>From the repository root, activate the virtual environment and start Jupyter Notebook:</li>
</ol><pre><code class="language-bash">jupyter notebook</code></pre><ol start="2">
  <li>Open and run <code>preprocessing.ipynb</code> first.</li>
  <li>After preprocessing finishes, run <code>text_embedding.ipynb</code>, <code>topics_extraction.ipynb</code>, or both. They can be run independently of one another.</li>
</ol>Before running the topic-extraction notebook, you can adjust the experiment settings in the first code cell. The following variables control the vocabulary, topic ranges, and amount of output:</p>
<pre><code class="language-python">
words_to_remove = {"no", "not", "nor"}
ngram_range = (1, 2)
max_features = 5000
min_frequency = 100
top_coherence_score = 3
words_per_topic = 10
lda_range = (2, 36, 2)  # (minimum, maximum, step)
lsa_range = (2, 36, 2)  # (minimum, maximum, step)</code></pre>
<ul><li><code>words_to_remove</code>: tokens excluded from the topic-modeling vocabulary.</li>
  <li><code>ngram_range</code>: n-gram sizes to include; <code>(1, 2)</code> includes unigrams and bigrams.</li>
  <li><code>max_features</code>: maximum number of terms retained by the vectorizer.</li>
  <li><code>min_frequency</code>: minimum number of documents in which a term must appear to be retained.</li>
  <li><code>top_coherence_score</code>: number of highest-scoring model configurations displayed for each approach.</li>
  <li><code>words_per_topic</code>: number of representative terms considered and displayed for each topic.</li>
  <li><code>lda_range</code> and <code>lsa_range</code>: topic-count or latent-dimension ranges, expressed as <code>(minimum, maximum, step)</code>.
<h2>Future development</h2>
<p>Expand the spell-checker whitelist with domain-specific vocabulary, including product names, brands, device models, and technical terms found in the reviews. This can help reduce inappropriate spelling corrections. 
Add a global variable to allow the user to set the topic coherence metric to use.
</p>
