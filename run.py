#!/usr/bin/env python3
"""
Personal Knowledge Base - CLI Interface
"""

import os
import sys
import argparse
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich import box
from dotenv import load_dotenv
# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.ingest import DocumentIngester
from src.query import KnowledgeBaseQuery
from src.models import QueryRequest

console = Console()
load_dotenv()

def print_header():
    """Print the application header."""
    console.clear()
    console.print(Panel(
        "[bold cyan]🧠 Personal Knowledge Base[/bold cyan]\n"
        "[green]Your AI-powered second brain[/green]\n\n"
        "Ask questions about your documents.\n"
        "Type 'exit' to quit.",
        title="Personal KB",
        border_style="cyan"
    ))
    console.print()


def ingest_command(args):
    """Ingest documents into the knowledge base."""
    console.print("\n[bold]📥 Ingesting Documents[/bold]\n")
    
    # Get document path
    doc_path = args.path or Prompt.ask("Enter document path (file or directory)")
    
    if not doc_path:
        console.print("[red]❌ No path provided[/red]")
        return
    
    # Initialize ingester
    ingester = DocumentIngester(
        chunk_size=args.chunk_size or 512,
        chunk_overlap=args.overlap or 50
    )
    
    # Ingest
    console.print(f"\n[cyan]Processing: {doc_path}[/cyan]")
    
    if os.path.isfile(doc_path):
        result = ingester.ingest(doc_path)
        if result.success:
            console.print(f"[green]✅ Ingested {result.chunks_stored} chunks[/green]")
        else:
            console.print(f"[red]❌ Failed: {result.error}[/red]")
    
    elif os.path.isdir(doc_path):
        results = ingester.ingest_directory(doc_path)
        success_count = sum(1 for r in results if r.success)
        total_chunks = sum(r.chunks_stored for r in results)
        console.print(f"[green]✅ Ingested {success_count} documents, {total_chunks} chunks[/green]")
        
        # Show details
        table = Table(title="Ingestion Results", box=box.ROUNDED)
        table.add_column("Document", style="cyan")
        table.add_column("Chunks", style="green")
        table.add_column("Status", style="yellow")
        
        for result in results:
            status = "✅" if result.success else "❌"
            table.add_row(
                os.path.basename(result.document),
                str(result.chunks_stored),
                status
            )
        
        console.print(table)
    
    else:
        console.print(f"[red]❌ Path not found: {doc_path}[/red]")


def query_command(args):
    """Interactive query mode."""
    # Initialize query system
    k = args.k or 4
    query_system = KnowledgeBaseQuery(k=k)
    
    print_header()
    
    # Show stats
    stats = query_system.get_stats()
    console.print(f"[dim]Knowledge base: {stats.get('total_chunks', 0)} chunks[/dim]\n")
    
    while True:
        # Get question
        question = Prompt.ask("[bold cyan]❓ Your question[/bold cyan]")
        
        if question.lower() in ["exit", "quit", "q"]:
            console.print("[yellow]👋 Goodbye![/yellow]")
            break
        
        if not question.strip():
            continue
        
        # Query
        with console.status("[bold yellow]🤔 Thinking...[/bold yellow]"):
            response = query_system.answer(QueryRequest(question=question, k=k))
        
        # Display answer
        console.print()
        console.print(Panel(
            response.answer,
            title="[bold green]💬 Answer[/bold green]",
            border_style="green"
        ))
        
        # Display sources
        if response.sources:
            console.print("\n[bold cyan]📖 Sources:[/bold cyan]")
            for source in response.sources:
                console.print(f"  • {source['source']}")
        
        console.print()


def stats_command(args):
    """Show knowledge base statistics."""
    console.print("\n[bold]📊 Knowledge Base Statistics[/bold]\n")
    
    # Get stats from ingester
    ingester = DocumentIngester()
    stats = ingester.get_stats()
    
    table = Table(title="Statistics", box=box.ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Total Chunks", str(stats.get("total_chunks", "N/A")))
    table.add_row("Embedding Model", stats.get("embedding_model", "N/A"))
    table.add_row("Chunk Size", str(stats.get("chunk_size", "N/A")))
    table.add_row("Persist Directory", stats.get("persist_directory", "N/A"))
    
    console.print(table)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Personal Knowledge Base")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents")
    ingest_parser.add_argument("path", nargs="?", help="Document path (file or directory)")
    ingest_parser.add_argument("--chunk-size", type=int, default=512, help="Chunk size in tokens")
    ingest_parser.add_argument("--overlap", type=int, default=50, help="Chunk overlap")
    
    # Query command
    query_parser = subparsers.add_parser("query", help="Interactive query mode")
    query_parser.add_argument("--k", type=int, default=4, help="Number of chunks to retrieve")
    
    # Stats command
    subparsers.add_parser("stats", help="Show knowledge base statistics")
    
    args = parser.parse_args()
    
    if args.command == "ingest":
        ingest_command(args)
    elif args.command == "query":
        query_command(args)
    elif args.command == "stats":
        stats_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
