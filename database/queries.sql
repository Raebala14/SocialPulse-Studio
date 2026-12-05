-- Run with SQLite against socialpulse.db. Aggregate ratios, not averages of ratios.
SELECT topic, COUNT(*) AS posts, SUM(views) AS views,
 ROUND(100.0*SUM(likes+shares+saves+comments_count)/NULLIF(SUM(views),0),2) AS engagement_rate,
 ROUND(1.0*SUM(saves)/NULLIF(SUM(shares),0),2) AS save_to_share,
 SUM(followers_gained) AS followers_gained, ROUND(AVG(viral_score),2) AS mean_viral_score
FROM content_metrics GROUP BY topic ORDER BY mean_viral_score DESC;
SELECT p.topic, COUNT(*) AS sampled_comments,
 ROUND(100.0*SUM(CASE WHEN c.label='Relatable' THEN 1 ELSE 0 END)/COUNT(*),2) AS relatable_pct
FROM audience_comments c JOIN content_metrics p ON p.post_id=c.post_id GROUP BY p.topic;
SELECT variant, COUNT(*) AS n, AVG(engagement_rate) AS mean_rate FROM ab_test_results GROUP BY variant;
SELECT * FROM recommendations ORDER BY predicted_viral_score DESC LIMIT 10;
