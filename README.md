# 鐢靛奖鎺ㄨ崘绯荤粺锛堢簿绠€浠撳簱锛?

鐢变富浠撳簱瀵煎嚭锛屼粎鍚?Next.js 鍓嶇 + 鎺ㄨ崘绠＄嚎鑴氭湰 + MovieLens 灏忔暟鎹泦鐩綍銆?

## 鐩綍缁撴瀯

- `project/project3/` 鈥?Next.js銆丳risma銆丼treamlit锛堣璇ョ洰褰?README锛?
- `project/project3.1.{1,2,3}/scripts/` 鈥?CF / SVD 鐩稿叧 Python 鑴氭湰锛堣 `ratings_merge` / `dynamic_recommend` 鍔ㄦ€佸姞杞斤級
- `data/ml-latest-small/` 鈥?闇€鍖呭惈 `movies.csv` 涓?**`ratings.csv`**

### 鏁版嵁闆?

鑻ユ湰鐩綍缂哄皯 `ratings.csv`锛岃鍒?[MovieLens/ml-latest-small](https://grouplens.org/datasets/movielens/latest/) 涓嬭浇骞惰В鍘嬪埌姝ょ洰褰曘€?

## 鎺ㄩ€佸埌 GitHub锛堢ず渚嬶級

```powershell
cd <鏈枃浠跺す璺緞>
git init
git branch -M main
git add -A
git commit -m "Initial: movie recommender stack"
git remote add origin https://github.com/<浣犵殑鐢ㄦ埛鍚?/<浠撳簱鍚?.git
git push -u origin main
```

涓嶈灏嗗惈瀵嗙爜鐨?`.env` 鎻愪氦杩涗粨搴撱€?

## Vercel

鍦ㄩ」鐩牴璁句负 **Root Directory**: `project/project3`锛屽苟閰嶇疆鐜鍙橀噺 `DATABASE_URL`锛圥ostgreSQL锛夈€?
