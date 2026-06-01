from nlp.run_pipeline import main, parse_args


if __name__ == "__main__":
    args = parse_args()
    main(limit=args.limit, enable_topics=args.enable_topics)
