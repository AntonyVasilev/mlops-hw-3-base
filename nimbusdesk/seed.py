from nimbusdesk import db
from nimbusdesk.domain import seed_domain
from nimbusdesk.retrieval import get_knowledge_index


def main():
    db.initialize()
    seed_domain()
    count = get_knowledge_index().seed()
    print(f"Seeded knowledge index: {count} chunks; existing tickets and memories preserved.")


if __name__ == "__main__":
    main()
