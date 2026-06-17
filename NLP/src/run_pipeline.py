from nlp.run_pipeline import main, parse_args


if __name__ == "__main__":
    args = parse_args()
    topic_provider = None
    if args.enable_topics or args.enable_topics_gpt:
        topic_provider = "openai"
    elif args.enable_topics_gemini:
        topic_provider = "gemini"
    main(
        limit=args.limit,
        enable_topics=bool(topic_provider),
        topic_provider=topic_provider,
        force=args.force,
    )
