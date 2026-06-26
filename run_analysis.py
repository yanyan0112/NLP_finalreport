import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from sklearn.cluster import AffinityPropagation
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE

class CrimePatternAnalyzer:
    def __init__(self, model_name: str = 'shibing624/text2vec-base-chinese'):
        """
        初始化分析器，載入 SBERT 模型並擴充 NER 特殊詞表
        """
        print(f"Loading SBERT model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.corpus_embeddings = None
        self.corpus_texts = []
        
    def add_ner_special_tokens(self, texts: list[str]):
        """
        從文本中自動萃取 [XXX_1] 格式的標籤，並加入 Tokenizer 的特殊詞表中
        避免 BERT 將自定義標籤切碎
        """
        # 使用正則表達式找出所有類似 [PERSON_1], [COMPANY_1] 的標籤
        special_tokens = set()
        for text in texts:
            tokens = re.findall(r'\[[A-Z_0-9]+\]', text)
            special_tokens.update(tokens)
            
        if special_tokens:
            print(f"Adding special tokens to tokenizer: {list(special_tokens)}")
            word_embedding_model = self.model._first_module()
            tokenizer = word_embedding_model.tokenizer
            
            # 將這些標籤加入特殊詞表
            num_added_toks = tokenizer.add_tokens(list(special_tokens), special_tokens=True)
            
            # 若有新增詞彙，必須調整底層模型的 Embedding 矩陣大小
            if num_added_toks > 0:
                word_embedding_model.auto_model.resize_token_embeddings(len(tokenizer))
                print(f"Resized model embeddings. Added {num_added_toks} tokens.")

    def build_index(self, crime_facts: list[str]):
        """
        將犯罪事實編碼並建立 FAISS ANN 索引
        """
        self.corpus_texts = crime_facts
        
        # 0. 在編碼前，確保所有特殊標籤已被註冊
        self.add_ner_special_tokens(crime_facts)
        
        print(f"Encoding {len(crime_facts)} crime facts...")
        
        # 1. 取得 Embeddings 並進行 L2 正規化 (為了計算 Cosine Similarity)
        self.corpus_embeddings = self.model.encode(crime_facts, normalize_embeddings=True)
        
        # 2. 建立 FAISS 索引 (使用 Inner Product)
        dimension = self.corpus_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.corpus_embeddings)
        print(f"FAISS index built successfully. Total vectors: {self.index.ntotal}")

    def search_similar_cases(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        """
        搜尋相似案例
        """
        if self.index is None:
            raise ValueError("Please build_index first!")
            
        # 查詢語句編碼與正規化
        query_vector = self.model.encode([query], normalize_embeddings=True)
        
        # FAISS 搜尋
        distances, indices = self.index.search(query_vector, top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            results.append((self.corpus_texts[idx], float(dist)))
        return results

    def cluster_patterns_ap(self, damping: float = 0.8, preference_percentile: float = 80.0) -> dict:
        """
        使用 Affinity Propagation 進行詐欺樣態分群
        :param damping: 阻尼係數 (0.5 ~ 1.0)，數值較高有助於避免震盪
        :param preference_percentile: 偏好值百分位數 (0 ~ 100)。數值越高，分群越細緻(群數越多)
        """
        print("Running Affinity Propagation clustering...")
        
        # 1. 計算餘弦相似度矩陣 (Cosine Similarity Matrix)
        # 由於向量已經 L2 正規化，內積即等同於餘弦相似度
        similarity_matrix = np.dot(self.corpus_embeddings, self.corpus_embeddings.T)
        
        # 2. 動態決定 Preference 值
        # sklearn 預設使用中位數(50%)。若要分得更細，可調高至 75% 甚至 90%
        pref_value = np.percentile(similarity_matrix, preference_percentile)
        print(f"Calculated Preference value at {preference_percentile}th percentile: {pref_value:.4f}")
        
        # 3. 初始化 AP 模型，指定 affinity 為 precomputed
        ap = AffinityPropagation(
            affinity='precomputed',
            damping=damping,
            preference=pref_value,
            random_state=42
        )
        ap.fit(similarity_matrix)
        
        labels = ap.labels_
        exemplars_indices = ap.cluster_centers_indices_
        
        # 整理分群結果
        clusters = {}
        for idx, label in enumerate(labels):
            if label not in clusters:
                clusters[label] = {
                    'exemplar': self.corpus_texts[exemplars_indices[label]],
                    'members': []
                }
            clusters[label]['members'].append(self.corpus_texts[idx])
            
        print(f"Discovered {len(clusters)} distinct crime patterns.")
        return clusters
    
    # 請將此方法加入到 CrimePatternAnalyzer 類別中
    def visualize_results(self, clusters: dict):
        """
        產生視覺化圖表與資料表
        包含：t-SNE 散點圖、Exemplar 展示、分類彙整表
        """
        if self.corpus_embeddings is None:
            raise ValueError("請先執行 build_index 建立向量！")

        print("\n開始產生視覺化圖表與彙整表...")

        # 為了散點圖對應，我們需要重建每個文本對應的 Label 陣列
        # 建立 text 到 label 的 mapping
        text_to_label = {}
        for cluster_id, data in clusters.items():
            for member in data['members']:
                text_to_label[member] = cluster_id
        
        # 依照 corpus_texts 的順序建立 labels 列表
        labels = [text_to_label[text] for text in self.corpus_texts]

        # ==========================================
        # 圖表 1: t-SNE 散點圖 (2D)
        # ==========================================
        # 由於範例資料量較小，perplexity 設低一點避免報錯 (預設為30)
        perplexity_value = 2
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity_value)
        embeddings_2d = tsne.fit_transform(self.corpus_embeddings)

        # 建立 DataFrame 方便繪圖
        df_plot = pd.DataFrame({
            'X': embeddings_2d[:, 0],
            'Y': embeddings_2d[:, 1],
            'Cluster': labels,
            'Text': [text[:30] + "..." for text in self.corpus_texts] # 截斷文字方便顯示
        })

        plt.figure(figsize=(10, 7))
        sns.scatterplot(
            data=df_plot, 
            x='X', 
            y='Y', 
            hue='Cluster', 
            palette='Set2', 
            s=100, 
            alpha=0.8
        )
        
        # 標註 Exemplar (中心點) 的位置
        for cluster_id, data in clusters.items():
            exemplar_text = data['exemplar']
            idx = self.corpus_texts.index(exemplar_text)
            plt.scatter(embeddings_2d[idx, 0], embeddings_2d[idx, 1], 
                        color='red', marker='X', s=200, edgecolor='black', label='Exemplar' if cluster_id == 0 else "")

        plt.title('Crime Patterns Clustering (t-SNE Projection)')
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        # 避免圖例重複顯示 Exemplar
        handles, plt_labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(plt_labels, handles))
        plt.legend(by_label.values(), by_label.keys(), title='Cluster ID', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.show()

        # ==========================================
        # 圖表 2 手法分類彙整表
        # ==========================================
        summary_data = []
        for cluster_id, data in clusters.items():
            summary_data.append({
                '群集編號 (Cluster ID)': cluster_id,
                '案件數量 (Count)': len(data['members']),
                '典範案件 (Exemplar)': data['exemplar'][:100] + "..." # 顯示前100字
            })
            
        df_summary = pd.DataFrame(summary_data)
        
        print("\n================= 手法分類彙整表 =================")
        # 使用 pandas 內建方法印出整齊的表格
        print(df_summary.to_markdown(index=False))
        

# ================= 使用範例 =================

if __name__ == "__main__":
    mock_crime_facts = [
        "[PERSON_1] 為規避繳納停車費，竟意圖為自己不法之利益，基於以不正方法由收費設備取得財產上利益之犯意，分別於如附表所示之進場時間，駕駛某車牌號碼之自用小客車，駛入 [COMPANY_1] 所經營位於 [LOCATION_1] 之停車場，將上開車輛停放在無計費設備之車道上，使該停車場收費設備未能感應，藉由車輛已停放而無法計算停車費用之方式，停放至如附表所示之出場時間始駛離該停車場，以此方法獲得免於繳納新臺幣 [MONEY_1] 元之不法利益。",
        "[PERSON_1] 前於 [DATE_1] 間，除任職於某區公所外，為促進當地土地開發，亦反覆從事土地帶看行為，為從事業務之人。緣 [PERSON_1] 於 [DATE_2] 間某日，在其位於 [LOCATION_1] 之住處，向其親屬之配偶 [PERSON_2] 佯稱：[LOCATION_2] 內有規劃休閒農業區，土地具增值潛力，投資必有獲利，因金主甚多，投資金額龐大，故小額投資者將不列姓名，倘 [PERSON_2] 欲投資，可記在其名下，再視獲利結果按比例分配利潤等語。[PERSON_2] 聽聞後有意投資，遂委託 [PERSON_1] 代為處理土地投資事宜，並於附表所示之匯款時間，將總計新臺幣 [MONEY_1] 元之款項，匯入 [PERSON_1] 指定之 [ACCOUNT_1] 帳戶內。",
        "[PERSON_1] 可預見將個人申辦之行動電話門號提供予身分不詳之人使用，可能遭詐欺集團以該行動電話門號遂行財產上犯罪之目的，竟仍以縱若有人持以犯罪，亦無違反其本意之幫助詐欺取財犯意，於 [DATE_1] 在 [LOCATION_1] 某電信公司門市，申辦行動電話門號後，於 [DATE_2] 前某時，在不詳地點，將上開門號 SIM 卡交付予詐騙集團成員，作為詐騙財物聯絡工具。嗣詐騙集團成員取得上開門號後，即與其他詐欺集團成員，共同意圖為自己不法之所有，基於詐欺取財之犯意聯絡，推由集團成員以通訊軟體 [APP_1] 暱稱不實身分，向被害人 [PERSON_2] 施以詐術，致其陷於錯誤而交付財物。",
        "[PERSON_1] 於 [DATE_1] 前某時，在不詳地點，意圖為自己不法之所有，基於詐欺得利之犯意，透過遊戲平台 [APP_1] 及通訊軟體 [APP_2] 結識 [PERSON_2] 後，向 [PERSON_2] 佯稱幫忙於網路遊戲儲值，後續將返還儲值金額予 [PERSON_2] 云云，致其陷於錯誤，先於 [DATE_1] 儲值新臺幣 [MONEY_1] 元；復於 [DATE_2] 再儲值新臺幣 [MONEY_2] 元至本案遊戲帳號綁定之 [APP_1] 錢包帳戶 [ACCOUNT_1] 內。嗣 [PERSON_1] 將本案遊戲帳號出賣予他人，且未依約返還款項，[PERSON_2] 始知受騙。",
        "[PERSON_1] 意圖為自己不法之所有，基於詐欺取財之犯意，於 [DATE_1] 向 [PERSON_2] 佯稱：可提供交易骨灰罐及塔位之服務，且須先繳交款項辦理減稅云云，致 [PERSON_2] 陷於錯誤，於 [DATE_2] 在 [LOCATION_1] 附近，交付新臺幣 [MONEY_1] 元予 [PERSON_1]。嗣 [PERSON_1] 收受款項後斷絕聯繫，[PERSON_2] 始悉受騙。",
        "[PERSON_3] 亦意圖為自己不法之所有，基於詐欺取財之犯意，於 [DATE_3] 向 [PERSON_2] 佯稱：可提供交易骨灰罐及塔位之服務，且須先交付節稅金云云，致 [PERSON_2] 陷於錯誤，接續於 [DATE_4] 在 [LOCATION_2] 交付款項予 [PERSON_3]。",
        "[PERSON_1] 知悉成年人以自己名義申辦行動電話門號並無特殊限制，且詐欺集團常利用他人申辦之行動電話門號遂行詐欺取財犯罪，以避免遭查緝，客觀上可以預見將自己所申辦之行動電話門號提供予不具信賴關係之人，可能成為詐欺犯罪工具，且依 [PERSON_1] 之智識程度與社會經驗，主觀上可預見及此，竟基於幫助詐欺之結果發生亦不違背其本意之不確定故意，於 [DATE_1] 申辦行動電話門號後，於翌日（[DATE_2]）某時許，在 [LOCATION_1]，將本案門號提供予真實姓名年籍不詳之成年人士 [PERSON_2] 使用。該 [PERSON_2] 所屬或其他詐欺犯罪成員取得本案門號後，即共同意圖為自己不法之所有，進而對被害人施以詐術。",
        "[PERSON_1] 明知代為提領不明之他人金融機構帳戶內之現金，係詐騙集團收取犯罪所得之犯罪手法，竟於 [DATE_1] 間，加入由 [PERSON_2] 等人共同組成 3 人以上以實施詐術為手段，且具有持續性、牟利性之有結構性組織之詐欺集團，並由本案詐欺集團不詳成員，先以不詳方法取得金融機構帳戶，復由不詳成員將各該帳戶之金融卡及提款密碼交付給集團幹部，再指示交付給 [PERSON_1] 等車手，由其等負責將被害人匯入之贓款提領一空。",
        "[PERSON_1] 依其智識及一般社會生活之通常經驗，可預見一般人取得他人行動電話門號之目的，可能利用作為犯罪工具之用，竟仍基於幫助詐欺取財之不確定故意，於 [DATE_1]，在 [LOCATION_1] 附近某處，將其向 [COMPANY_1] 申辦之行動電話門號之對價，出售予詐欺集團成員 [PERSON_2]，以此方式幫助 [PERSON_2] 所屬詐欺集團遂行詐欺取財之犯行。嗣 [PERSON_2] 所屬詐欺集團取得本案門號後，即共同意圖為自己不法之所有，基於詐欺取財之犯意，對被害人進行詐騙。",
        "[PERSON_1] 於 [DATE_1] 間，加入真實姓名年籍不詳、通訊軟體暱稱不實之成年人所屬之詐欺集團，擔任交幣車手，負責向被害人收取詐欺款項後再轉交集團上層。[PERSON_1] 與本案詐欺集團成員，共同意圖為自己不法之所有，基於三人以上共同犯詐欺取財、洗錢之犯意聯絡，由本案詐欺集團成員於 [DATE_2] 前某時起，以通訊軟體 [APP_1] 假冒客服身分，向 [PERSON_2] 佯稱：可使用 [APP_2] 投資應用程式投資獲利云云，致其陷於錯誤而陸續交付款項。",
        "[PERSON_1] 可預見如將金融機構帳戶存摺、提款卡及密碼等提供不相識之人使用，可能幫助他人利用該帳戶作為詐欺取財時指示受詐騙者匯款及行騙之人提款之工具，且受詐騙者匯入款項遭提領後，即遮斷資金流動軌跡，達到掩飾、隱匿犯罪所得之目的，竟仍不違背其本意，基於幫助詐欺取財及幫助洗錢之不確定故意，於 [DATE_1]，將其申設之 [BANK_1] 帳戶存摺、提款卡及密碼交付予詐欺集團成員使用，致被害人受騙匯款。"
    ]
    
    analyzer = CrimePatternAnalyzer()
    analyzer.build_index(mock_crime_facts)

    print("\n--- ANN 相似檢索測試 ---")
    query_text = "實施騙術詐取金錢"
    results = analyzer.search_similar_cases(query_text, top_k=5)
    for text, score in results:
        print(f"相似度: {score:.4f} | 案件: {text[:50]}...")

    print("\n--- Affinity Propagation 樣態歸納測試 ---")
    # 透過調高 preference_percentile (例如 85.0)，可以強迫 AP 吐出更細的分類
    clusters_result = analyzer.cluster_patterns_ap(damping=0.95, preference_percentile=85.0)
    for cluster_id, data in clusters_result.items():
        print(f"\n\n[樣態 {cluster_id}]")
        print(f"  典範案例 (Exemplar): {data['exemplar']}\n")
        print(f"  包含案件數: {len(data['members'])}\n")
        for i,subcase in enumerate(data['members'],1):
            print(f"  群內案件{i}: {subcase}\n")


    # analyzer.visualize_results(clusters_result)